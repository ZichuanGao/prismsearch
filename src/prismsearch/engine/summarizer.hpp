#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tokenizer.hpp"

namespace prismsearch {

// Query-biased extractive summarizer using string_view spans and thread_local scratch buffers
// so sentence scoring performs zero heap allocations per candidate sentence.
class ExtractiveSummarizer {
 public:
  ExtractiveSummarizer(int max_sentences = 2, int max_words = 45)
      : max_sentences_(std::max(1, max_sentences)), max_words_(std::max(8, max_words)) {}

  std::string Summarize(const std::string& text, const std::vector<std::string>& q_terms,
                        const std::vector<float>& q_weights) const {
    if (text.empty() || q_terms.empty()) {
      return SafeUtf8Prefix(text, 260);
    }

    struct QueryEntry {
      std::string_view term;
      float weight;
    };

    thread_local std::vector<std::pair<size_t, size_t>> sents;
    thread_local std::vector<std::pair<float, size_t>> scored;
    thread_local std::vector<QueryEntry> q_table;
    thread_local std::vector<uint8_t> hit_flags;
    thread_local std::vector<size_t> chosen;

    sents.clear();
    scored.clear();
    q_table.clear();

    SplitSentences(text, sents);
    if (sents.empty()) return SafeUtf8Prefix(text, 260);

    q_table.reserve(q_terms.size());
    for (size_t i = 0; i < q_terms.size(); ++i) {
      float w = (i < q_weights.size()) ? q_weights[i] : 1.0f;
      q_table.push_back({std::string_view(q_terms[i]), w});
    }
    hit_flags.assign(q_table.size(), 0);

    bool any_match = false;
    scored.reserve(sents.size());
    const std::string_view full_sv(text);

    for (size_t idx = 0; idx < sents.size(); ++idx) {
      const auto [s0, s1] = sents[idx];
      std::fill(hit_flags.begin(), hit_flags.end(), 0);
      float score = 0.0f;
      TokenizeBilingualView(full_sv.substr(s0, s1 - s0), [&](std::string_view tok) {
        for (size_t qi = 0; qi < q_table.size(); ++qi) {
          if (!hit_flags[qi] && q_table[qi].term == tok) {
            hit_flags[qi] = 1;
            score += q_table[qi].weight;
            break;
          }
        }
      });
      if (score > 0.0f) {
        any_match = true;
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

    chosen.clear();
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
      AppendTrimmedSentence(full_sv.substr(s0, s1 - s0), q_table, per_sent_budget, out);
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

  // Only scan long, selected sentences. For each possible right edge the most
  // recent occurrence of each query term suffices to score distinct coverage.
  template <typename QueryTable>
  static std::string_view FocusWindow(std::string_view sent, const QueryTable& q_table,
                                      size_t byte_budget) {
    if (sent.size() <= byte_budget) return sent;
    thread_local std::vector<size_t> last;
    last.assign(q_table.size(), std::string_view::npos);
    float best_score = 0.0f;
    size_t best_begin = 0, best_width = byte_budget;
    char word_buf[64];
    char folded[2];
    for (size_t end = 0; end < sent.size();) {
      const size_t start = end;
      uint32_t cp = NextUtf8Codepoint(sent, end);
      if (IsCombiningDiacritic(cp)) continue;
      int flen = FoldCodepointToAscii(cp, folded);
      bool is_word = false;
      size_t wlen = 0;
      if (flen > 0 && std::isalnum(static_cast<unsigned char>(folded[0]))) {
        is_word = true;
        for (int k = 0; k < flen && wlen < sizeof(word_buf); ++k) word_buf[wlen++] = folded[k];
        while (end < sent.size()) {
          size_t next_end = end;
          uint32_t ncp = NextUtf8Codepoint(sent, next_end);
          if (IsCombiningDiacritic(ncp)) {
            end = next_end;
            continue;
          }
          int nflen = FoldCodepointToAscii(ncp, folded);
          if (nflen > 0 && std::isalnum(static_cast<unsigned char>(folded[0]))) {
            for (int k = 0; k < nflen && wlen < sizeof(word_buf); ++k) word_buf[wlen++] = folded[k];
            end = next_end;
          } else {
            break;
          }
        }
        if (wlen == 1 && std::isalpha(static_cast<unsigned char>(word_buf[0])) && end < sent.size()) {
          size_t p1 = end;
          uint32_t cp1 = NextUtf8Codepoint(sent, p1);
          char f1[2];
          if (FoldCodepointToAscii(cp1, f1) == 1 && f1[0] == '#') {
            word_buf[wlen++] = '#';
            end = p1;
          } else if (FoldCodepointToAscii(cp1, f1) == 1 && f1[0] == '+' && p1 < sent.size()) {
            size_t p2 = p1;
            uint32_t cp2 = NextUtf8Codepoint(sent, p2);
            char f2[2];
            if (FoldCodepointToAscii(cp2, f2) == 1 && f2[0] == '+') {
              word_buf[wlen++] = '+';
              word_buf[wlen++] = '+';
              end = p2;
            }
          }
        }
      } else if (!IsCjkIdeograph(cp)) {
        continue;
      }

      float score = 0.0f;
      size_t begin = end;
      std::string_view folded_word(word_buf, wlen);
      for (size_t qi = 0; qi < q_table.size(); ++qi) {
        const auto term = q_table[qi].term;
        if (is_word) {
          if (end - start <= byte_budget && term == folded_word) {
            last[qi] = start;
          }
        } else if (term.size() <= byte_budget && term.size() <= end &&
                   sent.substr(end - term.size(), term.size()) == term) {
          last[qi] = end - term.size();
        }
        if (last[qi] != std::string_view::npos && end - last[qi] <= byte_budget) {
          score += q_table[qi].weight;
          begin = std::min(begin, last[qi]);
        }
      }
      // Prefer the tighter cluster on ties, leaving more room for context.
      if (score > best_score || (score > 0.0f && score == best_score && end - begin < best_width)) {
        best_score = score;
        best_begin = begin;
        best_width = end - begin;
      }
    }
    if (best_score == 0.0f) return SafeUtf8PrefixView(sent, byte_budget);
    const size_t padding = (byte_budget - best_width) / 2;
    size_t left = best_begin > padding ? best_begin - padding : 0;
    left = std::min(left, sent.size() - byte_budget);
    while (left < best_begin && (static_cast<unsigned char>(sent[left]) & 0xC0) == 0x80) ++left;
    while (left < best_begin) {
      size_t peek = left;
      if (!IsCombiningDiacritic(NextUtf8Codepoint(sent, peek))) break;
      left = peek;
    }
    return SafeUtf8PrefixView(sent.substr(left), byte_budget);
  }

  template <typename QueryTable>
  static void AppendTrimmedSentence(std::string_view sent, const QueryTable& q_table,
                                    size_t word_budget, std::string& out) {
    size_t spaces = 0;
    for (char c : sent) {
      if (c == ' ') ++spaces;
      if (static_cast<unsigned char>(c) >= 0x80 && sent.size() > word_budget * 6) {
        out += FocusWindow(sent, q_table, word_budget * 6);
        return;
      }
    }
    if (spaces < 3) {
      out += FocusWindow(sent, q_table, word_budget * 6);
      return;
    }

    thread_local std::vector<std::pair<size_t, size_t>> words;
    words.clear();
    size_t i = 0;
    const size_t n = sent.size();
    while (i < n) {
      while (i < n && std::isspace(static_cast<unsigned char>(sent[i]))) ++i;
      size_t w0 = i;
      while (i < n && !std::isspace(static_cast<unsigned char>(sent[i]))) ++i;
      if (i > w0) words.push_back({w0, i});
    }
    if (words.size() <= word_budget) {
      out.append(sent.data(), sent.size());
      return;
    }

    size_t best_idx = 0;
    float best_w = -1.0f;
    for (size_t idx = 0; idx < words.size(); ++idx) {
      std::string_view w_sv = sent.substr(words[idx].first, words[idx].second - words[idx].first);
      TokenizeBilingualView(w_sv, [&](std::string_view tok) {
        for (const auto& qe : q_table) {
          if (qe.term == tok && qe.weight > best_w) {
            best_w = qe.weight;
            best_idx = idx;
          }
        }
      });
    }

    size_t half = word_budget / 2;
    size_t win_start = (best_idx > half) ? (best_idx - half) : 0;
    if (win_start + word_budget > words.size()) {
      win_start = words.size() - word_budget;
    }
    size_t win_end = win_start + word_budget - 1;
    if (win_start > 0) out += "... ";
    std::string_view win_sv = sent.substr(words[win_start].first,
                                          words[win_end].second - words[win_start].first);
    out.append(win_sv.data(), win_sv.size());
    if (win_end + 1 < words.size()) out += " ...";
  }

  int max_sentences_;
  int max_words_;
};

}  // namespace prismsearch
