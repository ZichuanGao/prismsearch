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

// Decode one UTF-8 codepoint and advance `i`. Malformed bytes step by 1 and yield U+FFFD.
inline uint32_t NextUtf8Codepoint(std::string_view s, size_t& i) {
  const size_t n = s.size();
  unsigned char c0 = static_cast<unsigned char>(s[i]);
  if (c0 < 0x80) {
    ++i;
    return c0;
  }
  if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
    unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    if ((c1 & 0xC0) == 0x80) {
      uint32_t cp = ((c0 & 0x1FU) << 6) | (c1 & 0x3FU);
      if (cp >= 0x80) {
        i += 2;
        return cp;
      }
    }
  } else if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
    unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
    if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
      uint32_t cp = ((c0 & 0x0FU) << 12) | ((c1 & 0x3FU) << 6) | (c2 & 0x3FU);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        i += 3;
        return cp;
      }
    }
  } else if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
    unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
    unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
    if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
      uint32_t cp = ((c0 & 0x07U) << 18) | ((c1 & 0x3FU) << 12) |
                    ((c2 & 0x3FU) << 6) | (c3 & 0x3FU);
      if (cp >= 0x10000 && cp <= 0x10FFFF) {
        i += 4;
        return cp;
      }
    }
  }
  ++i;
  return 0xFFFD;
}

inline bool IsCombiningDiacritic(uint32_t cp) {
  return (cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x1AB0 && cp <= 0x1AFF) ||
         (cp >= 0x1DC0 && cp <= 0x1DFF) || (cp >= 0x20D0 && cp <= 0x20FF) ||
         (cp >= 0xFE20 && cp <= 0xFE2F);
}

inline bool IsCjkIdeograph(uint32_t cp) {
  return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
         (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2EBEF) ||
         (cp >= 0x30000 && cp <= 0x3134F);
}

// Fold ASCII, fullwidth ASCII, and accented Latin letters (Latin-1, Ext-A/B, Pinyin tones)
// into 1-2 lowercase ASCII bytes. Returns 0 when `cp` is not an ASCII/Latin character.
inline int FoldCodepointToAscii(uint32_t cp, char out[2]) {
  if (cp == 0x3000) {
    out[0] = ' ';
    return 1;
  }
  if (cp >= 0xFF01 && cp <= 0xFF5E) {
    cp -= 0xFEE0;
  }
  if (cp < 0x80) {
    out[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(cp)));
    return 1;
  }
  // Latin-1 Supplement letters (U+00C0..U+00FF, excluding U+00D7 multiply & U+00F7 divide)
  if (cp >= 0x00C0 && cp <= 0x00FF && cp != 0x00D7 && cp != 0x00F7) {
    uint32_t lo = (cp >= 0x00C0 && cp <= 0x00DE) ? (cp + 0x20) : cp;
    switch (lo) {
      case 0x00DF: out[0] = 's'; out[1] = 's'; return 2;
      case 0x00E6: out[0] = 'a'; out[1] = 'e'; return 2;
      case 0x00F0: out[0] = 'd'; return 1;
      case 0x00F8: out[0] = 'o'; return 1;
      case 0x00FE: out[0] = 't'; out[1] = 'h'; return 2;
      default:
        if (lo >= 0x00E0 && lo <= 0x00E5) { out[0] = 'a'; return 1; }
        if (lo == 0x00E7) { out[0] = 'c'; return 1; }
        if (lo >= 0x00E8 && lo <= 0x00EB) { out[0] = 'e'; return 1; }
        if (lo >= 0x00EC && lo <= 0x00EF) { out[0] = 'i'; return 1; }
        if (lo == 0x00F1) { out[0] = 'n'; return 1; }
        if (lo >= 0x00F2 && lo <= 0x00F6) { out[0] = 'o'; return 1; }
        if (lo >= 0x00F9 && lo <= 0x00FC) { out[0] = 'u'; return 1; }
        if (lo == 0x00FD || lo == 0x00FF) { out[0] = 'y'; return 1; }
    }
  }
  // Latin Extended-A (U+0100..U+017F)
  if (cp >= 0x0100 && cp <= 0x017F) {
    if (cp == 0x0132 || cp == 0x0133) { out[0] = 'i'; out[1] = 'j'; return 2; }
    if (cp == 0x0152 || cp == 0x0153) { out[0] = 'o'; out[1] = 'e'; return 2; }
    if (cp == 0x017F) { out[0] = 's'; return 1; }
    static constexpr char kExtA[128] = {
        'a','a','a','a','a','a','c','c','c','c','c','c','c','c','d','d',
        'd','d','e','e','e','e','e','e','e','e','e','e','g','g','g','g',
        'g','g','g','g','h','h','h','h','i','i','i','i','i','i','i','i',
        'i','i','i','i','j','j','k','k','k','l','l','l','l','l','l','l',
        'l','l','l','n','n','n','n','n','n','n','n','n','o','o','o','o',
        'o','o','o','o','r','r','r','r','r','r','s','s','s','s','s','s',
        's','s','t','t','t','t','t','t','u','u','u','u','u','u','u','u',
        'u','u','u','u','w','w','y','y','y','z','z','z','z','z','z','s'};
    out[0] = kExtA[cp - 0x0100];
    return 1;
  }
  // Pinyin caron/diaeresis vowels & Romanian comma-below in Latin Extended-B (U+01CD..U+021B)
  if (cp == 0x01CD || cp == 0x01CE) { out[0] = 'a'; return 1; }
  if (cp == 0x01CF || cp == 0x01D0) { out[0] = 'i'; return 1; }
  if (cp == 0x01D1 || cp == 0x01D2) { out[0] = 'o'; return 1; }
  if (cp >= 0x01D3 && cp <= 0x01DC) { out[0] = 'u'; return 1; }
  if (cp == 0x0218 || cp == 0x0219) { out[0] = 's'; return 1; }
  if (cp == 0x021A || cp == 0x021B) { out[0] = 't'; return 1; }
  if (cp == 0x1E9E) { out[0] = 's'; out[1] = 's'; return 2; }
  return 0;
}

inline bool IsUnicodeSeparator(uint32_t cp) {
  if (cp == 0x00A0 || cp == 0x00B7 || cp == 0x00D7 || cp == 0x00F7 || cp == 0x3000 ||
      cp == 0x30FB || cp == 0xFEFF) {
    return true;
  }
  if (cp >= 0x2000 && cp <= 0x206F) return true;
  if (cp >= 0x3001 && cp <= 0x303F && !(cp >= 0x3005 && cp <= 0x3007)) return true;
  if (cp >= 0xFE30 && cp <= 0xFE6F) return true;
  return false;
}

// Allocation-free streaming bilingual tokenizer emitting folded lowercase Latin/ASCII tokens
// and CJK 1/2-grams via stack buffers into `emit(std::string_view)`.
template <typename EmitFn>
inline void TokenizeBilingualView(std::string_view text, EmitFn&& emit) {
  const auto& stop = EnglishStopwords();
  const size_t n = text.size();

  thread_local std::vector<std::string_view> cjk_run;
  cjk_run.clear();

  char ascii_buf[64];
  char bigram_buf[8];
  char folded[2];

  auto flush_cjk = [&]() {
    if (cjk_run.size() == 1) {
      emit(cjk_run[0]);
    } else if (cjk_run.size() >= 2) {
      for (size_t k = 0; k + 1 < cjk_run.size(); ++k) {
        const size_t len1 = cjk_run[k].size();
        const size_t len2 = cjk_run[k + 1].size();
        if (len1 + len2 <= sizeof(bigram_buf)) {
          std::copy_n(cjk_run[k].data(), len1, bigram_buf);
          std::copy_n(cjk_run[k + 1].data(), len2, bigram_buf + len1);
          emit(std::string_view(bigram_buf, len1 + len2));
        }
      }
      for (const auto& ch : cjk_run) emit(ch);
    }
    cjk_run.clear();
  };

  for (size_t i = 0; i < n;) {
    const size_t cp_start = i;
    uint32_t cp = NextUtf8Codepoint(text, i);
    if (IsCombiningDiacritic(cp)) continue;

    int flen = FoldCodepointToAscii(cp, folded);
    if (flen > 0 && std::isalnum(static_cast<unsigned char>(folded[0]))) {
      if (!cjk_run.empty()) flush_cjk();
      size_t wlen = 0;
      std::string heap_fallback;
      auto append_folded = [&](const char* src, int count) {
        for (int k = 0; k < count; ++k) {
          if (wlen < sizeof(ascii_buf)) {
            ascii_buf[wlen] = src[k];
          } else {
            if (heap_fallback.empty()) heap_fallback.assign(ascii_buf, sizeof(ascii_buf));
            heap_fallback.push_back(src[k]);
          }
          ++wlen;
        }
      };
      append_folded(folded, flen);

      while (i < n) {
        size_t next_i = i;
        uint32_t next_cp = NextUtf8Codepoint(text, next_i);
        if (IsCombiningDiacritic(next_cp)) {
          i = next_i;
          continue;
        }
        int nflen = FoldCodepointToAscii(next_cp, folded);
        if (nflen > 0 && std::isalnum(static_cast<unsigned char>(folded[0]))) {
          append_folded(folded, nflen);
          i = next_i;
        } else {
          break;
        }
      }

      // One-character version numbers and language identifiers carry meaning:
      // "GPT-4", "C++" and "C#" (including fullwidth forms) must not collapse.
      if (wlen == 1 && std::isalpha(static_cast<unsigned char>(ascii_buf[0])) && i < n) {
        size_t p1 = i;
        uint32_t cp1 = NextUtf8Codepoint(text, p1);
        char f1[2];
        if (FoldCodepointToAscii(cp1, f1) == 1 && f1[0] == '#') {
          ascii_buf[wlen++] = '#';
          i = p1;
        } else if (FoldCodepointToAscii(cp1, f1) == 1 && f1[0] == '+' && p1 < n) {
          size_t p2 = p1;
          uint32_t cp2 = NextUtf8Codepoint(text, p2);
          char f2[2];
          if (FoldCodepointToAscii(cp2, f2) == 1 && f2[0] == '+') {
            ascii_buf[wlen++] = '+';
            ascii_buf[wlen++] = '+';
            i = p2;
          }
        }
      }

      if (wlen >= 2 || (wlen == 1 && std::isdigit(static_cast<unsigned char>(ascii_buf[0])))) {
        std::string_view tok = heap_fallback.empty()
                                   ? std::string_view(ascii_buf, wlen)
                                   : std::string_view(heap_fallback);
        if (!stop.count(tok)) emit(tok);
      }
    } else if (IsCjkIdeograph(cp)) {
      cjk_run.push_back(text.substr(cp_start, i - cp_start));
    } else {
      if (!cjk_run.empty()) flush_cjk();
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

// Normalize entity/phrase surface text: fold Latin diacritics & fullwidth ASCII, strip
// combining marks, and collapse ASCII/CJK punctuation & whitespace into single spaces.
inline std::string FoldEntityText(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  bool pending_space = false;
  char folded[2];

  for (size_t i = 0; i < s.size();) {
    const size_t cp_start = i;
    uint32_t cp = NextUtf8Codepoint(s, i);
    if (IsCombiningDiacritic(cp)) continue;

    int flen = FoldCodepointToAscii(cp, folded);
    if (flen > 0) {
      for (int k = 0; k < flen; ++k) {
        unsigned char c = static_cast<unsigned char>(folded[k]);
        if (std::isspace(c) || (std::ispunct(c) && c != '+' && c != '#')) {
          pending_space = !out.empty();
        } else {
          if (pending_space) out.push_back(' ');
          pending_space = false;
          out.push_back(static_cast<char>(c));
        }
      }
      continue;
    }

    if (IsUnicodeSeparator(cp)) {
      pending_space = !out.empty();
      continue;
    }

    if (pending_space) out.push_back(' ');
    pending_space = false;
    out.append(s.data() + cp_start, i - cp_start);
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
