#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace prismsearch {

inline const std::unordered_set<std::string_view>& EnglishStopwords() {
  static const std::unordered_set<std::string_view> kEnStop = {
      "the",  "a",    "an",    "of",    "in",   "on",   "at",    "to",   "for",
      "and",  "or",   "is",    "are",   "was",  "were", "be",    "been", "by",
      "with", "as",   "from",  "that",  "this", "it",   "its",   "which","who",
      "what", "when", "where", "how",   "did",  "do",   "does",  "has",  "have",
      "had",  "not",  "but",   "into",  "about","than", "then",  "also", "such"};
  return kEnStop;
}

// Allocation-free streaming bilingual tokenizer emitting lowercase ASCII tokens and CJK 1/2-grams
// via stack buffers into `emit(std::string_view)`.
template <typename EmitFn>
inline void TokenizeBilingualView(std::string_view text, EmitFn&& emit) {
  const auto& stop = EnglishStopwords();
  const size_t n = text.size();

  thread_local std::vector<std::string_view> cjk_run;
  cjk_run.clear();

  char ascii_buf[64];
  char bigram_buf[6];

  auto flush_cjk = [&]() {
    if (cjk_run.size() == 1) {
      emit(cjk_run[0]);
    } else if (cjk_run.size() >= 2) {
      for (size_t k = 0; k + 1 < cjk_run.size(); ++k) {
        std::copy_n(cjk_run[k].data(), 3, bigram_buf);
        std::copy_n(cjk_run[k + 1].data(), 3, bigram_buf + 3);
        emit(std::string_view(bigram_buf, 6));
      }
      for (const auto& ch : cjk_run) emit(ch);
    }
    cjk_run.clear();
  };

  for (size_t i = 0; i < n;) {
    unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) {
      if (!cjk_run.empty()) flush_cjk();
      if (std::isalnum(c)) {
        size_t wlen = 0;
        std::string heap_fallback;
        while (i < n && static_cast<unsigned char>(text[i]) < 0x80 &&
               std::isalnum(static_cast<unsigned char>(text[i]))) {
          char lc = static_cast<char>(std::tolower(static_cast<unsigned char>(text[i])));
          if (wlen < sizeof(ascii_buf)) {
            ascii_buf[wlen] = lc;
          } else {
            if (heap_fallback.empty()) heap_fallback.assign(ascii_buf, sizeof(ascii_buf));
            heap_fallback.push_back(lc);
          }
          ++wlen;
          ++i;
        }
        // One-character version numbers and language identifiers carry meaning:
        // "GPT-4", "C++" and "C#" must not collapse to an empty or identical query.
        if (wlen == 1 && std::isalpha(static_cast<unsigned char>(ascii_buf[0])) && i < n) {
          if (text[i] == '#') {
            ascii_buf[wlen++] = '#';
            ++i;
          } else if (i + 1 < n && text[i] == '+' && text[i + 1] == '+') {
            ascii_buf[wlen++] = '+';
            ascii_buf[wlen++] = '+';
            i += 2;
          }
        }
        if (wlen >= 2 || (wlen == 1 && std::isdigit(static_cast<unsigned char>(ascii_buf[0])))) {
          std::string_view tok = heap_fallback.empty()
                                     ? std::string_view(ascii_buf, wlen)
                                     : std::string_view(heap_fallback);
          if (!stop.count(tok)) emit(tok);
        }
      } else {
        ++i;
      }
    } else {
      int len = ((c & 0xE0) == 0xC0) ? 2 : (((c & 0xF0) == 0xE0) ? 3 : (((c & 0xF8) == 0xF0) ? 4 : 1));
      if (i + static_cast<size_t>(len) > n) len = 1;
      if (len == 3) {
        uint32_t cp = ((c & 0x0F) << 12) |
                      ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
                      (static_cast<unsigned char>(text[i + 2]) & 0x3F);
        if (cp >= 0x4E00 && cp <= 0x9FFF) {
          cjk_run.push_back(text.substr(i, 3));
        } else if (!cjk_run.empty()) {
          flush_cjk();
        }
      } else if (!cjk_run.empty()) {
        flush_cjk();
      }
      i += static_cast<size_t>(len);
    }
  }
  if (!cjk_run.empty()) flush_cjk();
}

inline std::vector<std::string> TokenizeBilingual(const std::string& text) {
  std::vector<std::string> toks;
  toks.reserve(text.size() / 4 + 4);
  TokenizeBilingualView(text, [&](std::string_view sv) { toks.emplace_back(sv); });
  return toks;
}

inline std::string ToLowerAscii(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    if (static_cast<unsigned char>(c) < 0x80) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
  }
  return out;
}

inline std::string SafeUtf8Prefix(const std::string& s, size_t max_bytes) {
  if (s.size() <= max_bytes) return s;
  size_t end = max_bytes;
  while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0) == 0x80) {
    --end;
  }
  return s.substr(0, end);
}

inline std::string_view SafeUtf8PrefixView(std::string_view s, size_t max_bytes) {
  if (s.size() <= max_bytes) return s;
  size_t end = max_bytes;
  while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0) == 0x80) {
    --end;
  }
  return s.substr(0, end);
}

inline bool IsAsciiWordChar(unsigned char c) { return std::isalnum(c) != 0; }

inline bool ContainsSpanSafe(const std::string& haystack_low, const std::string& needle_low) {
  if (needle_low.empty()) return false;
  bool is_ascii = true;
  for (unsigned char c : needle_low) {
    if (c >= 0x80) {
      is_ascii = false;
      break;
    }
  }
  if (is_ascii) {
    if (needle_low.size() < 3 || needle_low == "yes" || needle_low == "no" ||
        needle_low == "true" || needle_low == "false") {
      return false;
    }
    size_t pos = 0;
    while ((pos = haystack_low.find(needle_low, pos)) != std::string::npos) {
      bool left_ok = (pos == 0) || !IsAsciiWordChar(static_cast<unsigned char>(haystack_low[pos - 1]));
      size_t end = pos + needle_low.size();
      bool right_ok = (end >= haystack_low.size()) || !IsAsciiWordChar(static_cast<unsigned char>(haystack_low[end]));
      if (left_ok && right_ok) return true;
      pos += 1;
    }
    return false;
  }
  if (needle_low.size() < 3) return false;
  return haystack_low.find(needle_low) != std::string::npos;
}

struct FilterSpec {
  bool active = false;
  int min_year = -1;
  int max_year = 999999;
  std::string category;
};

inline FilterSpec ParseFilter(const std::string& expr) {
  FilterSpec fs;
  if (expr.empty()) return fs;
  std::stringstream ss(expr);
  std::string part;
  while (std::getline(ss, part, ';')) {
    size_t a = part.find_first_not_of(" \t");
    if (a == std::string::npos) continue;
    size_t b = part.find_last_not_of(" \t");
    part = part.substr(a, b - a + 1);
    if (part.rfind("year>=", 0) == 0) {
      fs.min_year = std::atoi(part.c_str() + 6);
      fs.active = true;
    } else if (part.rfind("year<=", 0) == 0) {
      fs.max_year = std::atoi(part.c_str() + 6);
      fs.active = true;
    } else if (part.rfind("year=", 0) == 0) {
      int y = std::atoi(part.c_str() + 5);
      fs.min_year = y;
      fs.max_year = y;
      fs.active = true;
    } else if (part.rfind("type=", 0) == 0) {
      fs.category = ToLowerAscii(part.substr(5));
      fs.active = true;
    }
  }
  return fs;
}

inline uint64_t SplitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t Fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

// Compile-time CRC32 lookup table (thread-safe, zero runtime initialization).
constexpr std::array<uint32_t, 256> BuildCrc32Table() {
  std::array<uint32_t, 256> table{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) {
      c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
    }
    table[i] = c;
  }
  return table;
}

inline constexpr std::array<uint32_t, 256> kCrc32Table = BuildCrc32Table();

inline uint32_t UpdateCRC32(uint32_t crc, const uint8_t* data, size_t len) {
  uint32_t c = crc ^ 0xFFFFFFFFU;
  for (size_t i = 0; i < len; ++i) {
    c = kCrc32Table[(c ^ data[i]) & 0xFFU] ^ (c >> 8);
  }
  return c ^ 0xFFFFFFFFU;
}

}  // namespace prismsearch
