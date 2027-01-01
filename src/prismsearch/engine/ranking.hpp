#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace prismsearch {

struct RankingOptions {
  float title_weight;
  float phrase_boost;
  float hash_rrf_weight;
  float dense_rrf_weight;

  void Validate() const {
    for (float x : {title_weight, phrase_boost, hash_rrf_weight, dense_rrf_weight}) {
      if (!std::isfinite(x) || x < 0 || x > 10)
        throw std::invalid_argument("Ranking weights must be finite and in [0,10]");
    }
    if (title_weight <= 0) throw std::invalid_argument("title_weight must be positive");
  }
};

// Preserve stop words and word order here. Posting tokens alone lose both.
// Match literal phrases on the candidate set, without a corpus-wide positional index.
inline std::string NormalizePhrase(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  bool pending_space = false;
  for (unsigned char c : s) {
    if (c < 128 && (std::isspace(c) || (std::ispunct(c) && c != '+' && c != '#'))) {
      pending_space = !out.empty();
      continue;
    }
    if (pending_space) out.push_back(' ');
    pending_space = false;
    out.push_back(static_cast<char>(c < 128 ? std::tolower(c) : c));
  }
  return out;
}

inline bool HasPhrase(const std::string& text, const std::string& phrase) {
  if (phrase.empty()) return false;
  auto word = [](unsigned char c) { return IsAsciiWordChar(c) || c == '+' || c == '#'; };
  for (size_t pos = text.find(phrase); pos != std::string::npos; pos = text.find(phrase, pos + 1)) {
    const size_t end = pos + phrase.size();
    if ((pos == 0 || !word(phrase.front()) || !word(text[pos - 1])) &&
        (end == text.size() || !word(phrase.back()) || !word(text[end])))
      return true;
  }
  return false;
}

struct QueryPlan {
  std::vector<std::string> tokens;
  std::vector<std::string> terms;
  std::vector<float> weights;
  std::string phrase;
  bool quoted = false;

  template <class Dictionary>
  QueryPlan(const std::string& query, const Dictionary& index) : tokens(TokenizeBilingual(query)) {
    std::unordered_set<std::string_view> seen;
    float sum = 0;
    for (const auto& t : tokens) {
      if (!seen.insert(t).second) continue;
      auto it = index.find(t);
      float w = it == index.end() ? 1.0f : it->second.idf;
      terms.push_back(t);
      weights.push_back(w);
      sum += w;
    }
    if (sum > 0)
      for (auto& w : weights) w /= sum;
    // A quoted entity in a longer question is a soft preference, never a hard filter.
    auto extract = [&](std::string_view left, std::string_view right) {
      auto start = query.find(left);
      if (start == std::string::npos) return false;
      start += left.size();
      const auto end = query.find(right, start);
      if (end == std::string::npos) return false;
      phrase = NormalizePhrase(std::string_view(query).substr(start, end - start));
      return !phrase.empty();
    };
    quoted = extract("\"", "\"") || extract("“", "”") || extract("《", "》");
    if (!quoted) phrase = NormalizePhrase(query);
  }
};

using ScoredList = std::vector<std::pair<uint32_t, float>>;

inline bool ScoreOrder(const std::pair<uint32_t, float>& a, const std::pair<uint32_t, float>& b) {
  return a.second != b.second ? a.second > b.second : a.first < b.first;
}

struct RankedDocument {
  uint32_t lid = 0;
  size_t lex_rank = 0, vec_rank = 0;
  size_t title_matched_terms = 0;
  float lexical_score = 0, vector_score = 0;
  float rrf_lexical = 0, rrf_vector = 0;
  float base = 0, score = 0;
  float title_coverage = 0;
  float phrase_signal = 0;
  float rerank_multiplier = 1.0f;
  bool exact_title = false;
  bool title_phrase = false;
  bool body_phrase = false;

  void Rescore(const QueryPlan& q, const std::string& title, const std::string& body, float boost) {
    const auto surface = NormalizePhrase(title);
    exact_title = !q.phrase.empty() && surface == q.phrase;
    title_phrase = HasPhrase(surface, q.phrase);
    // A single ordinary word in the body is already covered by BM25F.
    if (q.quoted || q.tokens.size() > 1) body_phrase = HasPhrase(NormalizePhrase(body), q.phrase);
    title_coverage = 0.0f;
    title_matched_terms = 0;
    auto title_tokens = TokenizeBilingual(title);
    for (size_t i = 0; i < q.terms.size(); ++i) {
      if (std::find(title_tokens.begin(), title_tokens.end(), q.terms[i]) != title_tokens.end()) {
        title_coverage += q.weights[i];
        ++title_matched_terms;
      }
    }
    phrase_signal = exact_title    ? 1.0f
                    : title_phrase ? 0.75f
                    : body_phrase  ? 0.5f
                                   : 0.0f;
    rerank_multiplier = 1.0f + boost * (0.8f * phrase_signal + 0.2f * title_coverage);
    score = base * rerank_multiplier;
  }

  std::map<std::string, float> Features() const {
    return {{"lexical_rank", static_cast<float>(lex_rank)},
            {"vector_rank", static_cast<float>(vec_rank)},
            {"lexical_score", lexical_score},
            {"vector_score", vector_score},
            {"rrf_lexical", rrf_lexical},
            {"rrf_vector", rrf_vector},
            {"exact_title", static_cast<float>(exact_title)},
            {"title_coverage", title_coverage},
            {"title_matched_terms", static_cast<float>(title_matched_terms)},
            {"phrase_match", static_cast<float>(title_phrase || body_phrase)},
            {"title_phrase", static_cast<float>(title_phrase)},
            {"body_phrase", static_cast<float>(body_phrase)},
            {"phrase_signal", phrase_signal},
            {"rerank_multiplier", rerank_multiplier},
            {"base_score", base},
            {"final_score", score}};
  }
};

// Hash vectors encode the same terms as BM25F. Use them to rerank lexical candidates only.
// External vectors may contribute new documents even with zero token overlap.
inline std::vector<RankedDocument> FuseCandidates(const ScoredList& lexical, const ScoredList& vec,
                                                  float vector_weight, bool dense) {
  std::vector<RankedDocument> rows;
  rows.reserve(lexical.size() + vec.size());
  std::unordered_map<uint32_t, size_t> where;
  if (vector_weight > 0) where.reserve(lexical.size());
  for (size_t i = 0; i < lexical.size(); ++i) {
    auto [lid, score] = lexical[i];
    if (vector_weight > 0) where.emplace(lid, rows.size());
    auto& row = rows.emplace_back();
    row.lid = lid;
    row.lexical_score = score;
    row.lex_rank = i + 1;
    if (vector_weight > 0) {
      row.rrf_lexical = 1.0f / (60 + row.lex_rank);
      row.base = row.rrf_lexical;
    } else {
      row.base = score;
    }
  }
  if (vector_weight > 0) {
    for (size_t i = 0; i < vec.size(); ++i) {
      auto [lid, score] = vec[i];
      auto it = where.find(lid);
      if (it == where.end() && !dense) continue;
      auto& row = it == where.end() ? rows.emplace_back() : rows[it->second];
      row.lid = lid;
      row.vector_score = score;
      row.vec_rank = i + 1;
      row.rrf_vector = vector_weight / (60 + row.vec_rank);
      row.base += row.rrf_vector;
    }
  }
  return rows;
}

}  // namespace prismsearch
