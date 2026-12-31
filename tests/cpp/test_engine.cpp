#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "search_env.hpp"

using namespace prismsearch;

static void TestPostingCodecs() {
  std::vector<uint8_t> enc_tmp;
  size_t cnt_d = 0, cnt_s = 0, cnt_b = 0;

  std::vector<uint32_t> ids_d = {3, 11, 27, 40, 102};
  std::vector<uint8_t> tfs_d = {1, 2, 3, 1, 4};
  CompressedPosting cp_d;
  cp_d.EncodeFromSorted(ids_d, tfs_d, 2.5f, cnt_d, cnt_s, cnt_b, enc_tmp);
  assert(cp_d.codec == CodecType::kDgap && cnt_d == 1);
  std::vector<uint32_t> dec_d;
  cp_d.ForEach([&](uint32_t d, uint8_t) { dec_d.push_back(d); });
  assert(dec_d == ids_d && cp_d.Contains(27) && !cp_d.Contains(28));

  std::vector<uint32_t> ids_s;
  std::vector<uint8_t> tfs_s;
  for (uint32_t i = 0; i < 300; ++i) {
    ids_s.push_back(i * 50 + 7);
    tfs_s.push_back(static_cast<uint8_t>((i % 10) + 1));
  }
  CompressedPosting cp_s;
  cp_s.EncodeFromSorted(ids_s, tfs_s, 1.8f, cnt_d, cnt_s, cnt_b, enc_tmp);
  assert(cp_s.codec == CodecType::kSimdBp128 && cnt_s == 1);
  std::vector<uint32_t> dec_s;
  cp_s.ForEach([&](uint32_t d, uint8_t) { dec_s.push_back(d); });
  assert(dec_s == ids_s && cp_s.Contains(ids_s[150]) && cp_s.Contains(ids_s.back()) &&
         !cp_s.Contains(ids_s[150] + 1));

  std::vector<uint32_t> ids_b;
  std::vector<uint8_t> tfs_b;
  for (uint32_t i = 0; i < 200; ++i) {
    ids_b.push_back(i * 2);
    tfs_b.push_back(1);
  }
  CompressedPosting cp_b;
  cp_b.EncodeFromSorted(ids_b, tfs_b, 0.9f, cnt_d, cnt_s, cnt_b, enc_tmp);
  assert(cp_b.codec == CodecType::kBitmap && cnt_b == 1);
  std::vector<uint32_t> dec_b;
  cp_b.ForEach([&](uint32_t d, uint8_t) { dec_b.push_back(d); });
  assert(dec_b == ids_b && cp_b.Contains(100) && !cp_b.Contains(101));

  std::cout << "  ok | posting_codecs (dgap, simd_bp128, bitmap)\n";
}

static void TestUint8DotParity() {
  constexpr size_t D = 384;
  std::mt19937 rng(12345);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> q(D), d(D);
  for (size_t i = 0; i < D; ++i) {
    q[i] = dist(rng);
    d[i] = dist(rng);
  }
  float qn = std::sqrt(DotFP32SIMD(q.data(), q.data(), D));
  float dn = std::sqrt(DotFP32SIMD(d.data(), d.data(), D));
  for (size_t i = 0; i < D; ++i) {
    q[i] /= qn;
    d[i] /= dn;
  }
  float exact = DotFP32SIMD(q.data(), d.data(), D);

  std::vector<uint8_t> d_u8(D);
  QuantizeFP32ToUint8(d.data(), d_u8.data(), D);
  std::vector<float> q_scaled(D);
  float q_bias = 0.0f;
  for (size_t i = 0; i < D; ++i) {
    q_scaled[i] = q[i] * (2.0f / 255.0f);
    q_bias += q[i];
  }
  float approx = DotUint8SIMD(q_scaled.data(), q_bias, d_u8.data(), D);
  float err = std::fabs(exact - approx);
  assert(err < 0.03f);
  std::cout << "  ok | simd_uint8_dot (384d abs_err=" << err << ")\n";
}

static void TestUtf8SummarizerAndFilter() {
  std::string zh = "人工智能大模型与搜索引擎架构深度融合实践";
  std::string cut = SafeUtf8Prefix(zh, 10);
  std::string_view cut_view = SafeUtf8PrefixView(zh, 10);
  assert(cut.size() == 9 && cut == "人工智" && cut_view == "人工智");

  std::string mixed = "Shirley Temple 2024世界人工智能大会";
  auto toks_alloc = TokenizeBilingual(mixed);
  std::vector<std::string> toks_view;
  TokenizeBilingualView(mixed, [&](std::string_view sv) { toks_view.emplace_back(sv); });
  assert(toks_alloc == toks_view && !toks_view.empty());

  FilterSpec fs = ParseFilter("year>=2023; year<=2025; type=Tech");
  assert(fs.active && fs.min_year == 2023 && fs.max_year == 2025 && fs.category == "tech");

  ExtractiveSummarizer sum(1, 20);
  std::string text =
      "First introductory sentence about general history. "
      "Second sentence states that Shirley Temple served as Chief of Protocol. "
      "Third sentence discusses unrelated weather.";
  std::string snippet = sum.Summarize(text, {"shirley", "temple", "protocol"}, {0.4f, 0.4f, 0.2f});
  assert(snippet.find("Chief of Protocol") != std::string::npos);
  std::cout << "  ok | utf8_zero_alloc_summarizer_and_filter\n";
}

static void TestColumnarFilterAndConcurrentBatch() {
  SearchEngine env(64, 4);
  env.AddDocument("D1", "Shirley Temple", "Shirley Temple served as Chief of Protocol of the United States.", 1976,
                  "person");
  env.AddDocument("D2", "Kiss and Tell", "Kiss and Tell is a 1945 comedy film starring Shirley Temple.", 1945,
                  "film");
  env.AddDocument("ZH1", "2024世界人工智能大会", "2024年7月世界人工智能大会在上海世博中心举办，发布了上海宣言。", 2024,
                  "event");
  env.AddDocument("ZH2", "2023世界人工智能大会", "2023年7月世界人工智能大会在上海世博中心举办。", 2023, "event");
  env.BuildIndex(true);

  auto empty_cat = env.Search("世界人工智能大会", "bm25", "type=nonexistent_category", 5);
  assert(empty_cat.hits.empty() && empty_cat.candidates_scored == 0);

  auto filtered = env.Search("世界人工智能大会", "bm25", "year>=2024;type=event", 5);
  assert(filtered.hits.size() == 1 && filtered.hits[0].doc_id == "ZH1");

  std::vector<std::string> queries = {"Shirley Temple", "世界人工智能大会", "Kiss and Tell", "上海宣言"};
  std::vector<std::string> modes = {"bm25", "hybrid", "bm25", "hybrid"};
  std::vector<std::string> filters = {"", "type=event", "year<=1950", "year>=2024"};

  auto ref = env.BatchSearch(queries, modes, filters, 3, 2, 45, true, 1);
  assert(ref.size() == 4 && !ref[0].hits.empty() && !ref[1].hits.empty());

  std::vector<SearchResponse> res_t1, res_t2;
  std::thread worker1([&]() {
    for (int iter = 0; iter < 16; ++iter) {
      res_t1 = env.BatchSearch(queries, modes, filters, 3, 2, 45, true, 1);
    }
  });
  std::thread worker2([&]() {
    for (int iter = 0; iter < 16; ++iter) {
      res_t2 = env.BatchSearch(queries, modes, filters, 3, 2, 45, true, 2);
    }
  });
  worker1.join();
  worker2.join();

  assert(res_t1.size() == ref.size() && res_t2.size() == ref.size());
  for (size_t i = 0; i < ref.size(); ++i) {
    assert(res_t1[i].hits.size() == ref[i].hits.size());
    assert(res_t2[i].hits.size() == ref[i].hits.size());
    for (size_t j = 0; j < ref[i].hits.size(); ++j) {
      assert(res_t1[i].hits[j].doc_id == ref[i].hits[j].doc_id);
      assert(res_t2[i].hits[j].doc_id == ref[i].hits[j].doc_id);
    }
  }
  std::cout << "  ok | columnar_filter_and_concurrent_batch\n";
}

static void TestSnapshotRoundTripAndCrc() {
  SearchEngine env1(128, 8);
  env1.AddDocument("D1", "Shirley Temple", "Shirley Temple served as Chief of Protocol of the United States.", 1976,
                   "person");
  env1.AddDocument("D2", "Kiss and Tell",
                   "Kiss and Tell is a 1945 comedy film starring Shirley Temple as Corliss Archer.", 1945, "film");
  env1.AddDocument("ZH1", "2024世界人工智能大会", "2024年7月世界人工智能大会在上海世博中心举办，发布了上海宣言。", 2024,
                   "event");
  env1.BuildIndex(true);

  const auto name = "prism-unit-" + std::to_string(std::random_device{}()) + ".psidx";
  const std::string snap = (std::filesystem::temp_directory_path() / name).string();
  env1.SaveIndex(snap);

  SearchEngine env2;
  env2.LoadIndex(snap);
  assert(env2.NumDocs() == env1.NumDocs());
  assert(env2.GetStats().vocab_size == env1.GetStats().vocab_size);
  assert(env2.GetStats().compressed_posting_bytes == env1.GetStats().compressed_posting_bytes);

  auto r1 = env1.Search("Shirley Temple Chief of Protocol", "hybrid", "", 3);
  auto r2 = env2.Search("Shirley Temple Chief of Protocol", "hybrid", "", 3);
  assert(r1.hits.size() == r2.hits.size() && !r1.hits.empty());
  for (size_t i = 0; i < r1.hits.size(); ++i) {
    assert(r1.hits[i].doc_id == r2.hits[i].doc_id);
    assert(std::fabs(r1.hits[i].score - r2.hits[i].score) < 1e-6f);
  }

  auto f_reloaded = env2.Search("世界人工智能大会", "bm25", "type=event;year>=2024", 3);
  assert(f_reloaded.hits.size() == 1 && f_reloaded.hits[0].doc_id == "ZH1");

  {
    std::fstream fs(snap, std::ios::binary | std::ios::in | std::ios::out);
    fs.seekp(20);
    char bad = 0x5A;
    fs.write(&bad, 1);
  }
  bool caught = false;
  try {
    SearchEngine env3;
    env3.LoadIndex(snap);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  std::remove(snap.c_str());
  assert(caught);
  std::cout << "  ok | binary_snapshot_v3_crc32\n";
}

static void TestRankFeaturesAndReplay() {
  SearchEngine engine(64, 4);
  for (int i = 0; i < 48; ++i) {
    engine.AddDocument(std::to_string(i), "Archive", i == 1 ? "red moon" : "moon red");
  }
  engine.BuildIndex(true);
  auto text = engine.Search("red moon", "bm25", "", 2);
  assert(text.hits[0].doc_id == "1");
  const auto& detail = text.hits[0].rank_features;
  assert(detail.at("lexical_rank") == 2 && detail.at("body_phrase") == 1);
  assert(detail.at("final_score") > detail.at("base_score"));
  auto hybrid = engine.Search("red moon", "hybrid", "", 2);
  assert(hybrid.hits[0].doc_id == "1");
  TrajectoryStep step;
  step.action = "search";
  step.query = "red moon";
  step.mode = "hybrid";
  for (const auto& hit : hybrid.hits) {
    step.returned_doc_ids.push_back(hit.doc_id);
    step.returned_snippets.push_back(hit.snippet);
  }
  auto trace = engine.ExplainTrajectory({step}, {"1", "47"}, "moon", 2);
  assert(trace.doc_traces[0].best_filtered_rank == 1);
  assert(trace.doc_traces[0].deep_filtered_rank == 2);
  assert(trace.doc_traces[1].best_filtered_rank == -1);
  assert(trace.doc_traces[1].deep_filtered_rank == 48);
  assert(trace.doc_traces[1].doc_stage_cause == "E3_RANK_CUTOFF");
  assert(engine.Search("nonexistentword", "hybrid").hits.empty());
  std::cout << "  ok | field_ranking_and_replay\n";
}

int main() {
  TestPostingCodecs();
  TestUint8DotParity();
  TestUtf8SummarizerAndFilter();
  TestColumnarFilterAndConcurrentBatch();
  TestSnapshotRoundTripAndCrc();
  TestRankFeaturesAndReplay();
  return 0;
}
