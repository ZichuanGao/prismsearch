#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace prismsearch {

inline std::vector<std::string> TokenizeBilingual(const std::string& text) {
  static const std::unordered_set<std::string> kEnStop = {
      "the",  "a",    "an",    "of",    "in",   "on",   "at",    "to",   "for",
      "and",  "or",   "is",    "are",   "was",  "were", "be",    "been", "by",
      "with", "as",   "from",  "that",  "this", "it",   "its",   "which","who",
      "what", "when", "where", "how",   "did",  "do",   "does",  "has",  "have",
      "had",  "not",  "but",   "into",  "about","than", "then",  "also", "such"};

  std::vector<std::string> toks;
  toks.reserve(text.size() / 4 + 4);
  const size_t n = text.size();
  std::vector<std::string> cjk_run;

  auto flush_cjk = [&]() {
    if (cjk_run.size() == 1) {
      toks.push_back(cjk_run[0]);
    } else if (cjk_run.size() >= 2) {
      for (size_t k = 0; k + 1 < cjk_run.size(); ++k) {
        toks.push_back(cjk_run[k] + cjk_run[k + 1]);
      }
      for (const auto& ch : cjk_run) toks.push_back(ch);
    }
    cjk_run.clear();
  };

  for (size_t i = 0; i < n;) {
    unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) {
      if (!cjk_run.empty()) flush_cjk();
      if (std::isalnum(c)) {
        std::string w;
        while (i < n && static_cast<unsigned char>(text[i]) < 0x80 &&
               std::isalnum(static_cast<unsigned char>(text[i]))) {
          w.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(text[i]))));
          ++i;
        }
        if (w.size() >= 2 && !kEnStop.count(w)) toks.push_back(std::move(w));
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
        } else {
          if (!cjk_run.empty()) flush_cjk();
        }
      } else {
        if (!cjk_run.empty()) flush_cjk();
      }
      i += static_cast<size_t>(len);
    }
  }
  if (!cjk_run.empty()) flush_cjk();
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

// Truncates a UTF-8 string to at most max_bytes without splitting multi-byte code points.
inline std::string SafeUtf8Prefix(const std::string& s, size_t max_bytes) {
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

inline uint32_t UpdateCRC32(uint32_t crc, const uint8_t* data, size_t len) {
  static uint32_t table[256];
  static bool initialized = false;
  if (!initialized) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
      }
      table[i] = c;
    }
    initialized = true;
  }
  uint32_t c = crc ^ 0xFFFFFFFFU;
  for (size_t i = 0; i < len; ++i) {
    c = table[(c ^ data[i]) & 0xFFU] ^ (c >> 8);
  }
  return c ^ 0xFFFFFFFFU;
}

}  // namespace prismsearch
