#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace prismsearch {

// Zero-allocation hot-path query-biased extractive summarizer supporting English and CJK text.
class ExtractiveSummarizer {
 public:
  ExtractiveSummarizer(int max_sentences = 2, int max_words = 45)
      : max_sentences_(std::max(1, max_sentences)), max_words_(std::max(8, max_words)) {}

  std::string Summarize(const std::string& text, const std::vector<std::string>& q_terms,
                        const std::vector<float>& q_weights) const {
    if (text.empty() || q_terms.empty()) {
      return SafeUtf8Prefix(text, 260);
    }

    thread_local std::vector<std::pair<size_t, size_t>> sents;
    thread_local std::vector<std::pair<float, size_t>> scored;
    sents.clear();
    scored.clear();

    SplitSentences(text, sents);
    if (sents.empty()) return SafeUtf8Prefix(text, 260);

    std::unordered_map<std::string, float> wmap;
    wmap.reserve(q_terms.size() * 2);
    for (size_t i = 0; i < q_terms.size(); ++i) {
      float w = (i < q_weights.size()) ? q_weights[i] : 1.0f;
      wmap[q_terms[i]] = w;
    }

    bool any_match = false;
    scored.reserve(sents.size());
    for (size_t idx = 0; idx < sents.size(); ++idx) {
      const auto [s0, s1] = sents[idx];
      std::string sub = text.substr(s0, s1 - s0);
      auto toks = TokenizeBilingual(sub);
      std::unordered_set<std::string> hit;
      float score = 0.0f;
      for (const auto& t : toks) {
        auto it = wmap.find(t);
        if (it != wmap.end() && hit.insert(t).second) {
          score += it->second;
        }
      }
      if (score > 0.0f) {
        any_match = true;
        // Mild lead-sentence preference breaks ties toward introductory facts.
        score += 0.02f / static_cast<float>(idx + 1);
      }
      scored.push_back({score, idx});
    }

    if (!any_match) {
      return SafeUtf8Prefix(text, 260);
    }

    const size_t keep = std::min<size_t>(static_cast<size_t>(max_sentences_), scored.size());
    std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                      [](const auto& a, const auto& b) {
                        return a.first != b.first ? a.first > b.first : a.second < b.second;
                      });

    std::vector<size_t> chosen;
    chosen.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
      if (scored[i].first > 0.0f || i == 0) chosen.push_back(scored[i].second);
    }
    std::sort(chosen.begin(), chosen.end());

    const size_t per_sent_budget = std::max<size_t>(
        8, static_cast<size_t>(max_words_) / std::max<size_t>(1, chosen.size()));

    std::string out;
    out.reserve(static_cast<size_t>(max_words_) * 6 + 32);
    for (size_t i = 0; i < chosen.size(); ++i) {
      const size_t s_idx = chosen[i];
      if (i > 0) {
        out += (chosen[i] == chosen[i - 1] + 1) ? " " : " ... ";
      }
      const auto [s0, s1] = sents[s_idx];
      std::string sent = text.substr(s0, s1 - s0);
      out += TrimSentenceToBudget(sent, wmap, per_sent_budget);
    }
    return out;
  }

 private:
  static void SplitSentences(const std::string& text, std::vector<std::pair<size_t, size_t>>& out) {
    const size_t n = text.size();
    size_t start = 0;
    auto push_trimmed = [&](size_t a, size_t b) {
      while (a < b && std::isspace(static_cast<unsigned char>(text[a]))) ++a;
      while (b > a && std::isspace(static_cast<unsigned char>(text[b - 1]))) --b;
      if (b > a) out.push_back({a, b});
    };

    for (size_t i = 0; i < n;) {
      unsigned char c = static_cast<unsigned char>(text[i]);
      if (c < 0x80) {
        if (c == '\n') {
          push_trimmed(start, i);
          start = i + 1;
        } else if (c == '.' || c == '!' || c == '?') {
          bool next_sep = (i + 1 == n) || std::isspace(static_cast<unsigned char>(text[i + 1])) ||
                          text[i + 1] == '"' || text[i + 1] == ')';
          bool prev_digit = (i > 0 && std::isdigit(static_cast<unsigned char>(text[i - 1])));
          bool next_digit = (i + 1 < n && std::isdigit(static_cast<unsigned char>(text[i + 1])));
          if (next_sep && !(c == '.' && prev_digit && next_digit) && (i - start >= 12)) {
            push_trimmed(start, i + 1);
            start = i + 1;
          }
        }
        ++i;
      } else {
        int len = ((c & 0xE0) == 0xC0) ? 2 : (((c & 0xF0) == 0xE0) ? 3 : (((c & 0xF8) == 0xF0) ? 4 : 1));
        if (i + static_cast<size_t>(len) > n) len = 1;
        if (len == 3) {
          std::string_view ch(text.data() + i, 3);
          if (ch == "。" || ch == "！" || ch == "？") {
            push_trimmed(start, i + 3);
            start = i + 3;
          }
        }
        i += static_cast<size_t>(len);
      }
    }
    if (start < n) push_trimmed(start, n);
  }

  static std::string TrimSentenceToBudget(const std::string& sent,
                                          const std::unordered_map<std::string, float>& wmap,
                                          size_t word_budget) {
    // Check if sentence is predominantly CJK (few ASCII spaces).
    size_t spaces = 0;
    for (char c : sent) {
      if (c == ' ') ++spaces;
    }
    if (spaces < 3) {
      const size_t max_bytes = word_budget * 6;
      if (sent.size() <= max_bytes) return sent;
      return SafeUtf8Prefix(sent, max_bytes);
    }

    // Split into whitespace-delimited words with byte spans.
    std::vector<std::pair<size_t, size_t>> words;
    size_t i = 0;
    const size_t n = sent.size();
    while (i < n) {
      while (i < n && std::isspace(static_cast<unsigned char>(sent[i]))) ++i;
      size_t w0 = i;
      while (i < n && !std::isspace(static_cast<unsigned char>(sent[i]))) ++i;
      if (i > w0) words.push_back({w0, i});
    }
    if (words.size() <= word_budget) return sent;

    // Locate the highest-weight matched word to center the sliding window.
    size_t best_idx = 0;
    float best_w = -1.0f;
    for (size_t idx = 0; idx < words.size(); ++idx) {
      auto toks = TokenizeBilingual(sent.substr(words[idx].first, words[idx].second - words[idx].first));
      for (const auto& t : toks) {
        auto it = wmap.find(t);
        if (it != wmap.end() && it->second > best_w) {
          best_w = it->second;
          best_idx = idx;
        }
      }
    }

    size_t half = word_budget / 2;
    size_t win_start = (best_idx > half) ? (best_idx - half) : 0;
    if (win_start + word_budget > words.size()) {
      win_start = words.size() - word_budget;
    }
    size_t win_end = win_start + word_budget - 1;
    std::string res = sent.substr(words[win_start].first, words[win_end].second - words[win_start].first);
    if (win_start > 0) res = "... " + res;
    if (win_end + 1 < words.size()) res += " ...";
    return res;
  }

  int max_sentences_;
  int max_words_;
};

}  // namespace prismsearch
