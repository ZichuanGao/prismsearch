#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "explain.hpp"
#include "posting_codec.hpp"
#include "ranking.hpp"
#include "simd_vector.hpp"
#include "summarizer.hpp"
#include "tokenizer.hpp"

namespace prismsearch {

struct SearchHit {
  std::string doc_id;
  std::string title;
  std::string snippet;
  float score = 0.0f;
  int year = 0;
  std::string category;
  size_t raw_chars = 0;
  size_t snippet_chars = 0;
  std::map<std::string, float> rank_features;
};

struct QueryDiagnostics {
  std::vector<std::string> terms;
  std::vector<float> term_weights;
  std::string phrase;
  bool phrase_quoted = false;
  bool filter_active = false;
  int filter_min_year = -1;
  int filter_max_year = 999999;
  std::string filter_category;
  size_t candidate_window = 0;
  size_t lexical_candidates = 0;
  size_t vector_candidates = 0;
  size_t fused_candidates = 0;
};

struct SearchResponse {
  std::vector<SearchHit> hits;
  double latency_us = 0.0;
  std::string route_used;
  size_t candidates_scored = 0;
  QueryDiagnostics query_features;
};

struct ReadResponse {
  bool found = false;
  std::string doc_id;
  std::string title;
  std::string content;
  int year = 0;
  std::string category;
  double latency_us = 0.0;
};

struct EngineStats {
  size_t doc_count = 0;
  size_t vocab_size = 0;
  size_t total_postings = 0;
  size_t raw_posting_bytes = 0;
  size_t compressed_posting_bytes = 0;
  size_t vector_dim = 0;
  size_t vector_uint8_bytes = 0;
  size_t count_dgap = 0;
  size_t count_simdbp = 0;
  size_t count_bitmap = 0;
};

class SearchEngine {
 public:
  static constexpr char kSnapshotMagic[8] = {'P', 'R', 'I', 'S', 'M', '0', '0', '3'};
  static constexpr uint32_t kSnapshotVersion = 3;

  explicit SearchEngine(size_t vec_dim = 128, size_t ivf_nlist = 64, float title_weight = 2.0f,
                        float phrase_boost = 0.35f, float hash_rrf_weight = 0.15f,
                        float dense_rrf_weight = 0.85f)
      : ranking_{title_weight, phrase_boost, hash_rrf_weight, dense_rrf_weight},
        vec_dim_(vec_dim),
        ivf_nlist_(ivf_nlist) {
    ranking_.Validate();
    if (!vec_dim || !ivf_nlist)
      throw std::invalid_argument("Vector dimensions and IVF list count must be positive");
  }

  void AddDocument(const std::string& doc_id, const std::string& title, const std::string& text,
                   int year = 0, const std::string& category = "") {
    if (doc_id.empty() || doc_id_to_lid_.count(doc_id))
      throw std::invalid_argument("Document IDs must be non-empty and unique");
    built_ = false;
    uint32_t lid = static_cast<uint32_t>(docs_.size());
    doc_id_to_lid_[doc_id] = lid;
    DocRecord rec;
    rec.doc_id = doc_id;
    rec.title = title;
    rec.text = text;
    rec.year = year;
    rec.category = ToLowerAscii(category);
    docs_.push_back(std::move(rec));
  }

  void BuildIndex(bool build_vectors = true) {
    const size_t N = docs_.size();
    if (N == 0) return;

    RebuildColumnarMetadata();

    struct Frequencies {
      uint32_t body = 0, title = 0;
    };
    struct RawPosting {
      uint32_t lid;
      uint8_t body, title;
    };
    std::unordered_map<std::string, std::vector<RawPosting>> raw_inv;
    doc_len_.assign(N, 0);
    title_len_.assign(N, 0);
    std::vector<std::vector<std::string>> doc_toks(build_vectors ? N : 0);
    for (uint32_t lid = 0; lid < N; ++lid) {
      auto title = TokenizeBilingual(docs_[lid].title);
      auto body = TokenizeBilingual(docs_[lid].text);
      title_len_[lid] = static_cast<uint32_t>(title.size());
      doc_len_[lid] = static_cast<uint32_t>(body.size());
      std::unordered_map<std::string, Frequencies> tf;
      for (const auto& t : title) ++tf[t].title;
      for (const auto& t : body) ++tf[t].body;
      for (const auto& [t, c] : tf) {
        raw_inv[t].push_back({lid, static_cast<uint8_t>(std::min(255u, c.body)),
                              static_cast<uint8_t>(std::min(255u, c.title))});
      }
      if (build_vectors) {
        body.insert(body.end(), std::make_move_iterator(title.begin()),
                    std::make_move_iterator(title.end()));
        doc_toks[lid] = std::move(body);
      }
    }
    RebuildFieldNorms();

    inverted_.clear();
    inverted_.reserve(raw_inv.size());
    stats_ = EngineStats{};
    stats_.doc_count = N;
    stats_.vocab_size = raw_inv.size();
    stats_.vector_dim = build_vectors ? vec_dim_ : 0;

    std::vector<uint32_t> id_tmp;
    std::vector<uint8_t> tf_tmp;
    std::vector<uint8_t> enc_tmp;
    for (auto& [term, list] : raw_inv) {
      const size_t df = list.size();
      float idf = static_cast<float>(std::log((N - df + 0.5) / (df + 0.5) + 1.0));
      FieldPosting cp;
      cp.title_tfs.resize(df);
      id_tmp.resize(df);
      tf_tmp.resize(df);
      for (size_t i = 0; i < df; ++i) {
        id_tmp[i] = list[i].lid;
        tf_tmp[i] = list[i].body;
        cp.title_tfs[i] = list[i].title;
      }
      stats_.total_postings += df;
      stats_.raw_posting_bytes += df * 4;

      cp.EncodeFromSorted(id_tmp, tf_tmp, idf, stats_.count_dgap, stats_.count_simdbp,
                          stats_.count_bitmap, enc_tmp);
      stats_.compressed_posting_bytes += cp.encoded_bytes;
      inverted_.emplace(term, std::move(cp));
    }

    has_vectors_ = build_vectors;
    external_embeddings_ = false;
    if (build_vectors) {
      vec_u8_.assign(N * vec_dim_, 128);
      std::vector<float> fp_tmp(vec_dim_, 0.0f);
      for (size_t i = 0; i < N; ++i) {
        ProjectTokensToNormalizedFP32(doc_toks[i], fp_tmp.data());
        QuantizeFP32ToUint8(fp_tmp.data(), &vec_u8_[i * vec_dim_], vec_dim_);
      }
      stats_.vector_uint8_bytes = vec_u8_.size();
      BuildIvfClustersUint8(vec_u8_, N, vec_dim_, ivf_nlist_, ivf_nlist_eff_, centroids_, ivf_lists_);
    } else {
      vec_u8_.clear();
      centroids_.clear();
      ivf_lists_.clear();
      ivf_nlist_eff_ = 0;
    }
    built_ = true;
  }

  void SetExternalEmbeddings(const float* fp32_matrix, size_t n_docs, size_t dim) {
    if (!built_ || !dim)
      throw std::invalid_argument("Build the index and use a nonempty embedding dimension first");
    if (n_docs != docs_.size()) {
      throw std::runtime_error("Embedding row count does not match doc_count");
    }
    for (size_t i = 0; i < dim * n_docs; ++i)
      if (!std::isfinite(fp32_matrix[i]))
        throw std::invalid_argument("Non-finite document embedding");
    vec_dim_ = dim;
    vec_u8_.assign(n_docs * vec_dim_, 128);
    std::vector<float> tmp(dim);
    for (size_t i = 0; i < n_docs; ++i) {
      const float* row = fp32_matrix + i * dim;
      float norm = std::sqrt(DotFP32SIMD(row, row, dim));
      if (norm > 1e-8f) {
        for (size_t j = 0; j < dim; ++j) tmp[j] = row[j] / norm;
      } else {
        std::fill(tmp.begin(), tmp.end(), 0.0f);
      }
      QuantizeFP32ToUint8(tmp.data(), &vec_u8_[i * vec_dim_], vec_dim_);
    }
    has_vectors_ = true;
    external_embeddings_ = true;
    stats_.vector_dim = vec_dim_;
    stats_.vector_uint8_bytes = vec_u8_.size();
    BuildIvfClustersUint8(vec_u8_, n_docs, vec_dim_, ivf_nlist_, ivf_nlist_eff_, centroids_, ivf_lists_);
  }

  void SaveIndex(const std::string& path) const {
    if (!built_) throw std::runtime_error("Cannot save an unbuilt SearchEngine index");
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Failed to open snapshot path for writing: " + path);

    uint32_t crc = 0;
    auto write_raw = [&](const void* ptr, size_t bytes) {
      if (bytes == 0) return;
      ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(bytes));
      crc = UpdateCRC32(crc, reinterpret_cast<const uint8_t*>(ptr), bytes);
    };
    auto write_pod = [&](const auto& v) { write_raw(&v, sizeof(v)); };
    auto write_str = [&](const std::string& s) {
      uint32_t len = static_cast<uint32_t>(s.size());
      write_pod(len);
      write_raw(s.data(), len);
    };

    ofs.write(kSnapshotMagic, 8);
    uint32_t ver = kSnapshotVersion;
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));

    write_pod(vec_dim_);
    write_pod(ivf_nlist_);
    write_pod(ivf_nlist_eff_);
    write_pod(avgdl_);
    uint8_t flags = (has_vectors_ ? 1 : 0) | (external_embeddings_ ? 2 : 0);
    write_pod(flags);
    write_pod(stats_);

    uint64_t n_docs = docs_.size();
    write_pod(n_docs);
    for (const auto& d : docs_) {
      write_str(d.doc_id);
      write_str(d.title);
      write_str(d.text);
      write_pod(d.year);
      write_str(d.category);
    }
    write_raw(doc_len_.data(), doc_len_.size() * sizeof(uint32_t));
    write_raw(title_len_.data(), title_len_.size() * sizeof(uint32_t));

    uint64_t n_terms = inverted_.size();
    write_pod(n_terms);
    for (const auto& [term, cp] : inverted_) {
      write_str(term);
      uint8_t c_u8 = static_cast<uint8_t>(cp.codec);
      write_pod(c_u8);
      write_pod(cp.first_doc);
      write_pod(cp.doc_count);
      write_pod(cp.idf);
      write_pod(cp.encoded_bytes);
      uint32_t plen = static_cast<uint32_t>(cp.encoded_payload_len);
      write_pod(plen);
      if (plen > 0) write_raw(cp.DataPtr(), plen);
      uint32_t tflen = static_cast<uint32_t>(cp.tfs.size());
      write_pod(tflen);
      if (tflen > 0) {
        write_raw(cp.tfs.data(), tflen);
        write_raw(cp.title_tfs.data(), tflen);
      }
    }

    uint64_t vu8_sz = vec_u8_.size();
    write_pod(vu8_sz);
    if (vu8_sz > 0) write_raw(vec_u8_.data(), vu8_sz);

    uint64_t cent_sz = centroids_.size();
    write_pod(cent_sz);
    if (cent_sz > 0) write_raw(centroids_.data(), cent_sz * sizeof(float));

    uint64_t ivf_sz = ivf_lists_.size();
    write_pod(ivf_sz);
    for (const auto& lst : ivf_lists_) {
      uint32_t lsz = static_cast<uint32_t>(lst.size());
      write_pod(lsz);
      if (lsz > 0) write_raw(lst.data(), lsz * sizeof(uint32_t));
    }

    ofs.write(reinterpret_cast<const char*>(&crc), sizeof(crc));
    if (!ofs) throw std::runtime_error("I/O error writing snapshot: " + path);
  }

  void LoadIndex(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Failed to open snapshot path for reading: " + path);

    char magic[8];
    uint32_t ver = 0;
    ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    const bool v2 = ifs && ver == 2 && std::memcmp(magic, "PRISM002", 8) == 0;
    if (!ifs || (!v2 && std::memcmp(magic, kSnapshotMagic, 8) != 0)) {
      throw std::runtime_error("Invalid PrismSearch snapshot magic header: " + path);
    }
    if (!v2 && ver != kSnapshotVersion) {
      throw std::runtime_error("Unsupported PrismSearch snapshot version");
    }

    built_ = false;
    uint32_t crc = 0;
    auto read_raw = [&](void* ptr, size_t bytes) {
      if (bytes == 0) return;
      ifs.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(bytes));
      if (!ifs) throw std::runtime_error("Truncated snapshot file: " + path);
      crc = UpdateCRC32(crc, reinterpret_cast<const uint8_t*>(ptr), bytes);
    };
    auto read_pod = [&](auto& v) { read_raw(&v, sizeof(v)); };
    auto read_str = [&](std::string& s) {
      uint32_t len = 0;
      read_pod(len);
      s.resize(len);
      if (len > 0) read_raw(&s[0], len);
    };

    read_pod(vec_dim_);
    read_pod(ivf_nlist_);
    read_pod(ivf_nlist_eff_);
    read_pod(avgdl_);
    uint8_t flags = 0;
    read_pod(flags);
    has_vectors_ = (flags & 1) != 0;
    external_embeddings_ = (flags & 2) != 0;
    read_pod(stats_);

    uint64_t n_docs = 0;
    read_pod(n_docs);
    docs_.clear();
    docs_.resize(n_docs);
    doc_id_to_lid_.clear();
    doc_id_to_lid_.reserve(n_docs);
    for (uint64_t i = 0; i < n_docs; ++i) {
      read_str(docs_[i].doc_id);
      read_str(docs_[i].title);
      read_str(docs_[i].text);
      read_pod(docs_[i].year);
      read_str(docs_[i].category);
      doc_id_to_lid_[docs_[i].doc_id] = static_cast<uint32_t>(i);
    }
    doc_len_.resize(n_docs);
    read_raw(doc_len_.data(), n_docs * sizeof(uint32_t));
    title_len_.resize(n_docs);
    if (!v2) read_raw(title_len_.data(), n_docs * sizeof(uint32_t));

    uint64_t n_terms = 0;
    read_pod(n_terms);
    inverted_.clear();
    inverted_.reserve(n_terms);
    std::vector<uint8_t> tmp_payload;
    for (uint64_t i = 0; i < n_terms; ++i) {
      std::string term;
      read_str(term);
      FieldPosting cp;
      uint8_t c_u8 = 0;
      read_pod(c_u8);
      cp.codec = static_cast<CodecType>(c_u8);
      read_pod(cp.first_doc);
      read_pod(cp.doc_count);
      read_pod(cp.idf);
      read_pod(cp.encoded_bytes);
      uint32_t plen = 0;
      read_pod(plen);
      if (plen > 0) {
        tmp_payload.resize(plen);
        read_raw(tmp_payload.data(), plen);
        cp.SetAlignedPayload(tmp_payload.data(), plen);
      }
      uint32_t tflen = 0;
      read_pod(tflen);
      if (tflen != cp.doc_count) throw std::runtime_error("Invalid posting frequency count");
      cp.tfs.resize(tflen);
      cp.title_tfs.resize(tflen);
      if (tflen > 0) {
        read_raw(cp.tfs.data(), tflen);
        if (!v2) read_raw(cp.title_tfs.data(), tflen);
      }
      inverted_.emplace(std::move(term), std::move(cp));
    }

    uint64_t vu8_sz = 0;
    read_pod(vu8_sz);
    vec_u8_.resize(vu8_sz);
    if (vu8_sz > 0) read_raw(vec_u8_.data(), vu8_sz);

    uint64_t cent_sz = 0;
    read_pod(cent_sz);
    centroids_.resize(cent_sz);
    if (cent_sz > 0) read_raw(centroids_.data(), cent_sz * sizeof(float));

    uint64_t ivf_sz = 0;
    read_pod(ivf_sz);
    ivf_lists_.resize(ivf_sz);
    for (uint64_t i = 0; i < ivf_sz; ++i) {
      uint32_t lsz = 0;
      read_pod(lsz);
      ivf_lists_[i].resize(lsz);
      if (lsz > 0) read_raw(ivf_lists_[i].data(), lsz * sizeof(uint32_t));
    }

    uint32_t stored_crc = 0;
    ifs.read(reinterpret_cast<char*>(&stored_crc), sizeof(stored_crc));
    if (!ifs || stored_crc != crc) {
      throw std::runtime_error("Snapshot CRC32 checksum mismatch: " + path);
    }
    if (v2) {
      // Legacy postings combined two title copies and the body. Recover their
      // original fields from the stored documents, not from saturated counts.
      inverted_.clear();
      if (!external_embeddings_) {
        BuildIndex(has_vectors_);
      } else {
        auto embeddings = std::move(vec_u8_);
        auto centers = std::move(centroids_);
        auto lists = std::move(ivf_lists_);
        BuildIndex(false);
        vec_u8_ = std::move(embeddings);
        centroids_ = std::move(centers);
        ivf_lists_ = std::move(lists);
        ivf_nlist_eff_ = ivf_lists_.size();
        external_embeddings_ = has_vectors_ = true;
        stats_.vector_dim = vec_dim_;
        stats_.vector_uint8_bytes = vec_u8_.size();
      }
      return;
    }
    RebuildFieldNorms();
    RebuildColumnarMetadata();
    built_ = true;
  }

  bool HasExternalEmbeddings() const { return external_embeddings_; }

  SearchResponse Search(const std::string& query, const std::string& mode = "bm25",
                        const std::string& filter_expr = "", size_t top_k = 5,
                        int summary_sents = 2, int summary_words = 45,
                        bool enable_summary = true,
                        const std::vector<float>& query_vec = {}) const {
    auto t0 = std::chrono::steady_clock::now();
    SearchResponse rsp;
    if (!built_ || docs_.empty()) return rsp;

    if (top_k == 0) return rsp;
    QueryPlan q(query, inverted_);
    const FilterSpec fs = ParseFilter(filter_expr);
    const size_t window = CandidateWindow(top_k);
    auto lanes = Retrieve(q, mode, fs, query_vec, window);
    rsp.route_used = lanes.route;
    rsp.candidates_scored = lanes.lexical.size() + lanes.vector.size();
    const auto ranked = Rank(q, lanes, true);

    rsp.query_features.terms = q.terms;
    rsp.query_features.term_weights = q.weights;
    rsp.query_features.phrase = q.phrase;
    rsp.query_features.phrase_quoted = q.quoted;
    rsp.query_features.filter_active = fs.active;
    rsp.query_features.filter_min_year = fs.min_year;
    rsp.query_features.filter_max_year = fs.max_year;
    rsp.query_features.filter_category = fs.category;
    rsp.query_features.candidate_window = window;
    rsp.query_features.lexical_candidates = lanes.lexical.size();
    rsp.query_features.vector_candidates = lanes.vector.size();
    rsp.query_features.fused_candidates = ranked.size();

    ExtractiveSummarizer summarizer(summary_sents, summary_words);
    const size_t keep = std::min(top_k, ranked.size());
    rsp.hits.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
      const auto& row = ranked[i];
      const auto lid = row.lid;
      const auto& d = docs_[lid];
      SearchHit h;
      h.doc_id = d.doc_id;
      h.title = d.title;
      h.score = row.score;
      h.rank_features = row.Features();
      h.year = d.year;
      h.category = d.category;
      h.raw_chars = d.text.size();
      if (enable_summary && !q.terms.empty() &&
          d.text.size() > static_cast<size_t>(summary_words * 4)) {
        h.snippet = summarizer.Summarize(d.text, q.terms, q.weights);
      } else {
        h.snippet = d.text;
      }
      h.snippet_chars = h.snippet.size();
      rsp.hits.push_back(std::move(h));
    }

    auto t1 = std::chrono::steady_clock::now();
    rsp.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return rsp;
  }

  // Thread-safe parallel batch search using directive-scoped num_threads (no global OMP mutation).
  std::vector<SearchResponse> BatchSearch(const std::vector<std::string>& queries,
                                          const std::vector<std::string>& modes,
                                          const std::vector<std::string>& filters,
                                          size_t top_k = 5, int summary_sents = 2,
                                          int summary_words = 45, bool enable_summary = true,
                                          int num_threads = 0,
                                          const std::vector<std::vector<float>>& query_vecs = {}) const {
    const size_t B = queries.size();
    std::vector<SearchResponse> out(B);
    static const std::vector<float> kEmptyVec;

#ifdef _OPENMP
    const int eff_threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 4) num_threads(eff_threads) if (B > 1 && eff_threads > 1)
#else
    (void)num_threads;
#endif
    for (size_t i = 0; i < B; ++i) {
      const std::string m = (i < modes.size() && !modes[i].empty()) ? modes[i] : "bm25";
      const std::string f = (i < filters.size()) ? filters[i] : "";
      const auto& qv = (i < query_vecs.size()) ? query_vecs[i] : kEmptyVec;
      out[i] = Search(queries[i], m, f, top_k, summary_sents, summary_words, enable_summary, qv);
    }
    return out;
  }

  ReadResponse ReadDoc(const std::string& doc_id, const std::string& focus_query = "",
                       int max_words = 120) const {
    auto t0 = std::chrono::steady_clock::now();
    ReadResponse rsp;
    rsp.doc_id = doc_id;
    auto it = doc_id_to_lid_.find(doc_id);
    if (it == doc_id_to_lid_.end()) return rsp;
    const auto& d = docs_[it->second];
    rsp.found = true;
    rsp.title = d.title;
    rsp.year = d.year;
    rsp.category = d.category;

    if (!focus_query.empty() && d.text.size() > static_cast<size_t>(max_words * 6)) {
      auto toks = TokenizeBilingual(focus_query);
      std::vector<std::string> uniq;
      std::unordered_set<std::string> seen;
      for (const auto& t : toks) {
        if (seen.insert(t).second) uniq.push_back(t);
      }
      std::vector<float> w(uniq.size(), uniq.empty() ? 1.0f : 1.0f / static_cast<float>(uniq.size()));
      ExtractiveSummarizer summarizer(4, max_words);
      rsp.content = summarizer.Summarize(d.text, uniq, w);
    } else {
      rsp.content = d.text;
    }
    auto t1 = std::chrono::steady_clock::now();
    rsp.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return rsp;
  }

  ExplainResult ExplainTrajectory(const std::vector<TrajectoryStep>& steps,
                                  const std::vector<std::string>& gold_doc_ids,
                                  const std::string& gold_answer, size_t top_k = 5) const {
    // Cache each step and filter variant once across all supporting documents.
    // A wider first-stage candidate pool is diagnostic only. Keep its ranks
    // separate so it cannot silently change the ranks shown to the agent.
    using RankMap = std::unordered_map<uint32_t, ReplayRanks>;
    std::unordered_map<const TrajectoryStep*, RankMap> filtered, unfiltered;
    const auto window = CandidateWindow(top_k);
    auto replay_rank = [&](const TrajectoryStep& st, const FilterSpec& fs, uint32_t glid) {
      auto& cache = fs.active ? filtered : unfiltered;
      auto [it, first] = cache.try_emplace(&st);
      auto& ranks = it->second;
      if (first && built_) {
        QueryPlan q(st.query, inverted_);
        auto lanes = Retrieve(q, st.mode, fs, st.query_vec, std::max<size_t>(500, window));
        // The lane order is independent of truncation (including score ties).
        auto deep_lanes = lanes;
        deep_lanes.Truncate(500);
        const auto deep = Rank(q, deep_lanes, false);
        for (size_t i = 0; i < std::min<size_t>(500, deep.size()); ++i)
          ranks[deep[i].lid].deep = static_cast<int>(i + 1);
        lanes.Truncate(window);
        const auto online = Rank(q, lanes, true);
        for (size_t i = 0; i < online.size(); ++i)
          ranks[online[i].lid].online = static_cast<int>(i + 1);
      }
      auto pos = ranks.find(glid);
      return pos == ranks.end() ? ReplayRanks{} : pos->second;
    };
    return RunExplainTrajectory(docs_, doc_id_to_lid_, replay_rank, steps, gold_doc_ids, gold_answer, top_k);
  }

  EngineStats GetStats() const { return stats_; }
  size_t NumDocs() const { return docs_.size(); }

 private:
  struct Retrieval {
    ScoredList lexical, vector;
    float vector_weight = 0;
    std::string route;

    void Truncate(size_t window) {
      if (lexical.size() > window) lexical.resize(window);
      if (vector.size() > window) vector.resize(window);
    }
  };

  // Preserve the first-stage window across search, batch and trajectory replay.
  size_t CandidateWindow(size_t k) const {
    if (k > docs_.size() / 4) return docs_.size();
    return std::min(docs_.size(), std::max<size_t>(30, k * 4));
  }

  Retrieval Retrieve(const QueryPlan& q, const std::string& mode, const FilterSpec& fs,
                     const std::vector<float>& vec, size_t window) const {
    Retrieval out;
    RunBM25(q.terms, fs, window, out.lexical);
    out.route = fs.active ? "bm25+filter" : "bm25";
    if (mode != "hybrid" || !has_vectors_) return out;

    const float weight =
        external_embeddings_ ? ranking_.dense_rrf_weight : ranking_.hash_rrf_weight;
    if (weight == 0) return out;
    const float* query_vector = nullptr;
    if (external_embeddings_) {
      // Never compare a token-hash query with learned document embeddings.
      const float norm = vec.size() == vec_dim_ ? DotFP32SIMD(vec.data(), vec.data(), vec_dim_) : 0;
      if (!std::isfinite(norm) || norm < 1e-16f) {
        out.route += "+dense_query_unavailable";
        return out;
      }
      query_vector = vec.data();
    } else if (!vec.empty() || out.lexical.empty()) {
      out.route += vec.empty() ? "+no_lexical_match" : "+hash_index_external_query";
      return out;
    }

    std::string vector_route;
    RunVectorSearch(q.tokens, query_vector, fs, window, out.vector, vector_route);
    out.vector_weight = weight;
    out.route = std::string("hybrid(bm25+") + (external_embeddings_ ? "dense:" : "hash:") +
                vector_route + ")";
    return out;
  }

  std::vector<RankedDocument> Rank(const QueryPlan& q, const Retrieval& lanes, bool rerank) const {
    auto rows =
        FuseCandidates(lanes.lexical, lanes.vector, lanes.vector_weight, external_embeddings_);
    for (auto& row : rows) {
      if (rerank) {
        const auto& doc = docs_[row.lid];
        row.Rescore(q, doc.title, doc.text, ranking_.phrase_boost);
      } else {
        row.score = row.base;
      }
    }
    std::sort(rows.begin(), rows.end(), [](const RankedDocument& a, const RankedDocument& b) {
      return a.score != b.score ? a.score > b.score : a.lid < b.lid;
    });
    return rows;
  }

  struct FieldPosting : CompressedPosting {
    // Parallel with tfs (body). A single doc ID stream gives the union df.
    std::vector<uint8_t> title_tfs;
  };

  void RebuildFieldNorms() {
    auto normalize = [](const std::vector<uint32_t>& lengths, float b,
                        std::vector<float>& inverse) {
      const double sum = std::accumulate(lengths.begin(), lengths.end(), 0.0);
      const double mean = sum > 0 ? sum / lengths.size() : 1.0;
      inverse.resize(lengths.size());
      for (size_t i = 0; i < lengths.size(); ++i)
        inverse[i] = static_cast<float>(1.0 / (1.0 - b + b * lengths[i] / mean));
      return mean;
    };
    avgdl_ = normalize(doc_len_, 0.75f, body_norm_);
    normalize(title_len_, 0.30f, title_norm_);
  }

  struct CompiledFilter {
    bool active = false;
    bool impossible = false;
    int16_t min_year = -32768;
    int16_t max_year = 32767;
    int cat_id = -1;  // -1 => any category; >= 0 => exact cat_id
  };

  void RebuildColumnarMetadata() {
    const size_t N = docs_.size();
    doc_years_.resize(N);
    doc_cat_ids_.resize(N);
    cat_to_id_.clear();
    cat_postings_.clear();

    for (uint32_t i = 0; i < N; ++i) {
      int y = std::clamp(docs_[i].year, -32000, 32000);
      doc_years_[i] = static_cast<int16_t>(y);
      const std::string& cat = docs_[i].category;
      auto it = cat_to_id_.find(cat);
      uint16_t cid = 0;
      if (it == cat_to_id_.end()) {
        cid = static_cast<uint16_t>(cat_postings_.size());
        cat_to_id_[cat] = cid;
        cat_postings_.emplace_back();
      } else {
        cid = it->second;
      }
      doc_cat_ids_[i] = cid;
      cat_postings_[cid].push_back(i);
    }
  }

  CompiledFilter CompileFilter(const FilterSpec& fs) const {
    CompiledFilter cf;
    if (!fs.active) return cf;
    cf.active = true;
    if (fs.min_year > 0) cf.min_year = static_cast<int16_t>(std::clamp(fs.min_year, -32000, 32000));
    if (fs.max_year < 999999) cf.max_year = static_cast<int16_t>(std::clamp(fs.max_year, -32000, 32000));
    if (cf.min_year > cf.max_year) {
      cf.impossible = true;
      return cf;
    }
    if (!fs.category.empty()) {
      auto it = cat_to_id_.find(fs.category);
      if (it == cat_to_id_.end()) {
        cf.impossible = true;
      } else {
        cf.cat_id = static_cast<int>(it->second);
      }
    }
    return cf;
  }

  inline bool MatchCompiledFilter(uint32_t lid, const CompiledFilter& cf) const {
    if (!cf.active) return true;
    int16_t y = doc_years_[lid];
    if (y < cf.min_year || y > cf.max_year) return false;
    if (cf.cat_id >= 0 && doc_cat_ids_[lid] != static_cast<uint16_t>(cf.cat_id)) return false;
    return true;
  }

  void RunBM25(const std::vector<std::string>& q_terms, const FilterSpec& fs, size_t keep_k,
               std::vector<std::pair<uint32_t, float>>& out) const {
    out.clear();
    if (q_terms.empty()) return;
    CompiledFilter cf = CompileFilter(fs);
    if (cf.impossible) return;

    thread_local std::vector<uint32_t> stamp;
    thread_local std::vector<float> acc;
    thread_local uint32_t cur_gen = 0;
    thread_local std::vector<uint32_t> touched;
    if (stamp.size() < docs_.size()) {
      stamp.assign(docs_.size(), 0);
      acc.assign(docs_.size(), 0.0f);
      cur_gen = 1;
    } else if (++cur_gen == 0) {
      std::fill(stamp.begin(), stamp.end(), 0);
      cur_gen = 1;
    }
    touched.clear();

    constexpr float k1 = 1.2f;

    for (const auto& t : q_terms) {
      auto it = inverted_.find(t);
      if (it == inverted_.end()) continue;
      const auto& cp = it->second;
      const float idf = cp.idf;
      size_t offset = 0;
      cp.ForEach([&](uint32_t lid, uint8_t tf_u8) {
        const uint8_t title_tf = cp.title_tfs[offset++];
        if (cf.active && !MatchCompiledFilter(lid, cf)) return;
        // BM25F: combine normalized field frequencies *before* saturation.
        const float tf =
            tf_u8 * body_norm_[lid] + ranking_.title_weight * title_tf * title_norm_[lid];
        const float denom = tf + k1;
        float sc = idf * (tf * (k1 + 1.0f)) / denom;
        if (stamp[lid] != cur_gen) {
          stamp[lid] = cur_gen;
          acc[lid] = sc;
          touched.push_back(lid);
        } else {
          acc[lid] += sc;
        }
      });
    }
    out.reserve(touched.size());
    for (uint32_t lid : touched) out.push_back({lid, acc[lid]});
    size_t k = std::min(keep_k, out.size());
    std::partial_sort(out.begin(), out.begin() + k, out.end(), ScoreOrder);
    out.resize(k);
  }

  void ProjectTokensToNormalizedFP32(const std::vector<std::string>& toks, float* out) const {
    std::fill(out, out + vec_dim_, 0.0f);
    for (const auto& t : toks) {
      auto it = inverted_.find(t);
      float w = (it != inverted_.end()) ? it->second.idf : 1.0f;
      uint64_t h = Fnv1a(t);
      for (int k = 0; k < 4; ++k) {
        uint64_t r = SplitMix64(h + static_cast<uint64_t>(k) * 0x9e3779b9ULL);
        size_t d = r % vec_dim_;
        float sgn = (r & 128ULL) ? 1.0f : -1.0f;
        out[d] += sgn * w;
      }
    }
    float norm = std::sqrt(DotFP32SIMD(out, out, vec_dim_));
    if (norm > 1e-8f) {
      for (size_t i = 0; i < vec_dim_; ++i) out[i] /= norm;
    }
  }

  void RunVectorSearch(const std::vector<std::string>& qtoks, const float* query_vec_ext,
                       const FilterSpec& fs, size_t keep_k,
                       std::vector<std::pair<uint32_t, float>>& out,
                       std::string& route_name) const {
    out.clear();
    CompiledFilter cf = CompileFilter(fs);
    if (cf.impossible) {
      route_name = "avx2_u8_empty_filter";
      return;
    }

    std::vector<float> q_fp(vec_dim_, 0.0f);
    if (query_vec_ext != nullptr) {
      float norm = std::sqrt(DotFP32SIMD(query_vec_ext, query_vec_ext, vec_dim_));
      if (norm > 1e-8f) {
        for (size_t j = 0; j < vec_dim_; ++j) q_fp[j] = query_vec_ext[j] / norm;
      }
    } else {
      ProjectTokensToNormalizedFP32(qtoks, q_fp.data());
    }

    std::vector<float> q_scaled(vec_dim_);
    float q_bias = 0.0f;
    for (size_t j = 0; j < vec_dim_; ++j) {
      q_scaled[j] = q_fp[j] * (2.0f / 255.0f);
      q_bias += q_fp[j];
    }

    if (cf.active) {
      thread_local std::vector<uint32_t> allowed;
      allowed.clear();
      if (cf.cat_id >= 0) {
        // Scan only the matching category's posting list instead of all N documents.
        const auto& cat_lids = cat_postings_[static_cast<size_t>(cf.cat_id)];
        allowed.reserve(cat_lids.size());
        for (uint32_t lid : cat_lids) {
          int16_t y = doc_years_[lid];
          if (y >= cf.min_year && y <= cf.max_year) allowed.push_back(lid);
        }
      } else {
        // Contiguous int16_t array scan (620 KB for 155k docs -> L2/L3 cache resident).
        const size_t N = doc_years_.size();
        for (uint32_t i = 0; i < N; ++i) {
          int16_t y = doc_years_[i];
          if (y >= cf.min_year && y <= cf.max_year) allowed.push_back(i);
        }
      }

      double sel = static_cast<double>(allowed.size()) / std::max<size_t>(1, docs_.size());
      if (sel <= 0.02 || allowed.size() <= 4096) {
        route_name = "avx2_u8_prefilter";
        out.reserve(allowed.size());
        for (uint32_t d : allowed) {
          out.push_back({d, DotUint8SIMD(q_scaled.data(), q_bias, &vec_u8_[d * vec_dim_], vec_dim_)});
        }
        size_t k = std::min(keep_k, out.size());
        std::partial_sort(out.begin(), out.begin() + k, out.end(), ScoreOrder);
        out.resize(k);
        return;
      }
    }

    route_name = cf.active ? "avx2_u8_ivf_filter" : "avx2_u8_ivf";
    size_t nprobe = std::min<size_t>(8, ivf_nlist_eff_);
    std::vector<std::pair<float, uint32_t>> cs(ivf_nlist_eff_);
    for (size_t c = 0; c < ivf_nlist_eff_; ++c) {
      cs[c] = {DotFP32SIMD(q_fp.data(), &centroids_[c * vec_dim_], vec_dim_), static_cast<uint32_t>(c)};
    }
    std::partial_sort(cs.begin(), cs.begin() + nprobe, cs.end(), [](const auto& a, const auto& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    for (size_t p = 0; p < nprobe; ++p) {
      for (uint32_t d : ivf_lists_[cs[p].second]) {
        if (cf.active && !MatchCompiledFilter(d, cf)) continue;
        out.push_back({d, DotUint8SIMD(q_scaled.data(), q_bias, &vec_u8_[d * vec_dim_], vec_dim_)});
      }
    }
    size_t k = std::min(keep_k, out.size());
    std::partial_sort(out.begin(), out.begin() + k, out.end(), ScoreOrder);
    out.resize(k);
  }

  RankingOptions ranking_;
  std::vector<uint32_t> title_len_;
  std::vector<float> body_norm_, title_norm_;
  std::vector<DocRecord> docs_;
  std::unordered_map<std::string, uint32_t> doc_id_to_lid_;
  std::vector<uint32_t> doc_len_;
  std::vector<int16_t> doc_years_;
  std::vector<uint16_t> doc_cat_ids_;
  std::unordered_map<std::string, uint16_t> cat_to_id_;
  std::vector<std::vector<uint32_t>> cat_postings_;
  double avgdl_ = 1.0;
  std::unordered_map<std::string, FieldPosting> inverted_;

  size_t vec_dim_ = 128;
  size_t ivf_nlist_ = 64;
  size_t ivf_nlist_eff_ = 0;
  bool has_vectors_ = false;
  bool external_embeddings_ = false;
  bool built_ = false;
  std::vector<uint8_t> vec_u8_;
  std::vector<float> centroids_;
  std::vector<std::vector<uint32_t>> ivf_lists_;
  EngineStats stats_;
};

}  // namespace prismsearch
