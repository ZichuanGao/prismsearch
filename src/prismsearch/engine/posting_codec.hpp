#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace prismsearch {

enum class CodecType : uint8_t { kSingle = 0, kDgap = 1, kSimdBp128 = 2, kBitmap = 3 };

namespace detail {

inline void AppendVarint(uint32_t v, std::vector<uint8_t>& out) {
  while (v >= 0x80U) {
    out.push_back(static_cast<uint8_t>((v & 0x7FU) | 0x80U));
    v >>= 7;
  }
  out.push_back(static_cast<uint8_t>(v));
}

inline uint32_t ReadVarint(const uint8_t*& p) {
  uint32_t result = 0;
  int shift = 0;
  while (true) {
    uint8_t b = *p++;
    result |= static_cast<uint32_t>(b & 0x7FU) << shift;
    if ((b & 0x80U) == 0) break;
    shift += 7;
  }
  return result;
}

inline uint8_t BitWidth32(uint32_t v) {
  return (v == 0) ? 0 : static_cast<uint8_t>(32 - __builtin_clz(v));
}

// Packs 128 32-bit values at fixed bit width b into 16 * b bytes (LSB-first bit stream).
inline void Pack128(const uint32_t* in, uint8_t b, uint8_t* out) {
  if (b == 0) return;
  const size_t nbytes = static_cast<size_t>(b) * 16;
  std::memset(out, 0, nbytes);
  if (b == 32) {
    std::memcpy(out, in, 128 * sizeof(uint32_t));
    return;
  }
  const uint64_t mask = (uint64_t{1} << b) - 1;
  uint64_t bit_buf = 0;
  int bits_in_buf = 0;
  size_t byte_pos = 0;
  for (int i = 0; i < 128; ++i) {
    bit_buf |= (static_cast<uint64_t>(in[i]) & mask) << bits_in_buf;
    bits_in_buf += b;
    while (bits_in_buf >= 8) {
      out[byte_pos++] = static_cast<uint8_t>(bit_buf & 0xFFU);
      bit_buf >>= 8;
      bits_in_buf -= 8;
    }
  }
  if (bits_in_buf > 0) {
    out[byte_pos] = static_cast<uint8_t>(bit_buf & 0xFFU);
  }
}

// Unpacks 128 32-bit deltas at bit width b and applies SSE2 vectorized prefix sum.
inline void Unpack128AndPrefixSum(const uint8_t* in, uint8_t b, uint32_t prev_doc, uint32_t* out) {
  if (b == 0) {
    std::fill(out, out + 128, prev_doc);
    return;
  }
  if (b == 32) {
    std::memcpy(out, in, 128 * sizeof(uint32_t));
  } else {
    const uint64_t mask = (uint64_t{1} << b) - 1;
    uint64_t bit_buf = 0;
    int bits_in_buf = 0;
    size_t byte_pos = 0;
    const size_t total_bytes = static_cast<size_t>(b) * 16;
    for (int i = 0; i < 128; ++i) {
      while (bits_in_buf < b && byte_pos < total_bytes) {
        bit_buf |= static_cast<uint64_t>(in[byte_pos++]) << bits_in_buf;
        bits_in_buf += 8;
      }
      out[i] = static_cast<uint32_t>(bit_buf & mask);
      bit_buf >>= b;
      bits_in_buf -= b;
    }
  }

  // Vectorized 4-lane SSE2 prefix sum (Hillis-Steele scan) over the 128 deltas.
  __m128i carry = _mm_set1_epi32(static_cast<int>(prev_doc));
  for (int i = 0; i < 128; i += 4) {
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(out + i));
    v = _mm_add_epi32(v, _mm_slli_si128(v, 4));
    v = _mm_add_epi32(v, _mm_slli_si128(v, 8));
    v = _mm_add_epi32(v, carry);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), v);
    carry = _mm_shuffle_epi32(v, _MM_SHUFFLE(3, 3, 3, 3));
  }
}

}  // namespace detail

// Adaptive compressed posting list selecting between D-gap varint, SIMD-BP128, and 64-bit Bitmap.
struct CompressedPosting {
  CodecType codec = CodecType::kSingle;
  uint32_t first_doc = 0;
  uint32_t doc_count = 0;
  float idf = 0.0f;
  std::vector<uint8_t> aligned_buf;
  size_t aligned_offset = 0;
  size_t encoded_payload_len = 0;
  size_t encoded_bytes = 0;
  std::vector<uint8_t> tfs;

  const uint8_t* DataPtr() const {
    return aligned_buf.empty() ? nullptr : (aligned_buf.data() + aligned_offset);
  }

  void SetAlignedPayload(const uint8_t* src, size_t len) {
    encoded_payload_len = len;
    if (len == 0) {
      aligned_buf.clear();
      aligned_offset = 0;
      return;
    }
    aligned_buf.assign(len + 32, 0);
    uintptr_t base = reinterpret_cast<uintptr_t>(aligned_buf.data());
    uintptr_t aligned = (base + 15) & ~static_cast<uintptr_t>(15);
    aligned_offset = static_cast<size_t>(aligned - base);
    std::memcpy(aligned_buf.data() + aligned_offset, src, len);
  }

  void EncodeFromSorted(const std::vector<uint32_t>& ids, const std::vector<uint8_t>& tf_vec,
                        float term_idf, size_t& cnt_dgap, size_t& cnt_simdbp, size_t& cnt_bitmap,
                        std::vector<uint8_t>& enc_tmp) {
    doc_count = static_cast<uint32_t>(ids.size());
    first_doc = ids.empty() ? 0 : ids[0];
    idf = term_idf;
    tfs = tf_vec;

    if (doc_count <= 1) {
      codec = CodecType::kSingle;
      encoded_bytes = doc_count * 4;
      SetAlignedPayload(nullptr, 0);
      return;
    }

    const uint32_t span = ids.back() - ids.front() + 1;
    const double density = static_cast<double>(doc_count) / std::max<uint32_t>(1, span);
    enc_tmp.clear();

    if (doc_count < 64) {
      codec = CodecType::kDgap;
      for (size_t i = 1; i < doc_count; ++i) {
        detail::AppendVarint(ids[i] - ids[i - 1], enc_tmp);
      }
      cnt_dgap++;
    } else if (density >= 0.115 && span <= 1000000) {
      codec = CodecType::kBitmap;
      const size_t nwords = (span + 63) / 64;
      enc_tmp.assign(nwords * sizeof(uint64_t), 0);
      uint64_t* words = reinterpret_cast<uint64_t*>(enc_tmp.data());
      for (uint32_t d : ids) {
        uint32_t rel = d - first_doc;
        words[rel >> 6] |= (uint64_t{1} << (rel & 63U));
      }
      cnt_bitmap++;
    } else {
      codec = CodecType::kSimdBp128;
      // Format: [num_blocks:u32] then per block: [max_doc:u32][bit_width:u8][16*b packed bytes],
      // followed by LEB128 varint tail for remaining (< 128) doc IDs after first_doc.
      const uint32_t rem_count = doc_count - 1;
      const uint32_t nblocks = rem_count / 128;
      enc_tmp.resize(4);
      std::memcpy(enc_tmp.data(), &nblocks, 4);

      uint32_t deltas[128];
      std::vector<uint8_t> block_buf;
      size_t idx = 1;
      for (uint32_t blk = 0; blk < nblocks; ++blk) {
        uint32_t max_delta = 0;
        for (int k = 0; k < 128; ++k, ++idx) {
          uint32_t diff = ids[idx] - ids[idx - 1];
          deltas[k] = diff;
          if (diff > max_delta) max_delta = diff;
        }
        uint32_t block_max_doc = ids[idx - 1];
        uint8_t b = detail::BitWidth32(max_delta);
        const size_t old_sz = enc_tmp.size();
        const size_t packed_len = static_cast<size_t>(b) * 16;
        enc_tmp.resize(old_sz + 5 + packed_len);
        std::memcpy(enc_tmp.data() + old_sz, &block_max_doc, 4);
        enc_tmp[old_sz + 4] = b;
        if (packed_len > 0) {
          detail::Pack128(deltas, b, enc_tmp.data() + old_sz + 5);
        }
      }
      for (; idx < doc_count; ++idx) {
        detail::AppendVarint(ids[idx] - ids[idx - 1], enc_tmp);
      }
      cnt_simdbp++;
    }

    encoded_bytes = enc_tmp.size() + 4;
    SetAlignedPayload(enc_tmp.data(), enc_tmp.size());
  }

  template <typename Fn>
  void ForEach(Fn&& fn) const {
    if (doc_count == 0) return;
    if (codec == CodecType::kSingle) {
      fn(first_doc, tfs[0]);
      return;
    }
    const uint8_t* ptr = DataPtr();
    if (codec == CodecType::kDgap) {
      uint32_t cur = first_doc;
      fn(cur, tfs[0]);
      for (uint32_t i = 1; i < doc_count; ++i) {
        cur += detail::ReadVarint(ptr);
        fn(cur, tfs[i]);
      }
    } else if (codec == CodecType::kBitmap) {
      const size_t nwords = encoded_payload_len / sizeof(uint64_t);
      const uint64_t* words = reinterpret_cast<const uint64_t*>(ptr);
      uint32_t tf_idx = 0;
      for (size_t w = 0; w < nwords; ++w) {
        uint64_t bits = words[w];
        uint32_t base = first_doc + static_cast<uint32_t>(w << 6);
        while (bits != 0) {
          uint32_t tz = static_cast<uint32_t>(__builtin_ctzll(bits));
          fn(base + tz, tfs[tf_idx++]);
          bits &= (bits - 1);
        }
      }
    } else if (codec == CodecType::kSimdBp128) {
      uint32_t cur = first_doc;
      fn(cur, tfs[0]);
      uint32_t nblocks = 0;
      std::memcpy(&nblocks, ptr, 4);
      ptr += 4;
      uint32_t decoded[128];
      uint32_t pos = 1;
      for (uint32_t blk = 0; blk < nblocks; ++blk) {
        uint8_t b = ptr[4];
        ptr += 5;
        detail::Unpack128AndPrefixSum(ptr, b, cur, decoded);
        ptr += static_cast<size_t>(b) * 16;
        for (int k = 0; k < 128; ++k, ++pos) {
          fn(decoded[k], tfs[pos]);
        }
        cur = decoded[127];
      }
      for (; pos < doc_count; ++pos) {
        cur += detail::ReadVarint(ptr);
        fn(cur, tfs[pos]);
      }
    }
  }

  bool Contains(uint32_t target_doc) const {
    if (doc_count == 0) return false;
    if (target_doc == first_doc) return true;
    if (target_doc < first_doc || doc_count == 1) return false;
    const uint8_t* ptr = DataPtr();

    if (codec == CodecType::kBitmap) {
      const uint32_t rel = target_doc - first_doc;
      const size_t w = rel >> 6;
      const size_t nwords = encoded_payload_len / sizeof(uint64_t);
      if (w >= nwords) return false;
      const uint64_t* words = reinterpret_cast<const uint64_t*>(ptr);
      return ((words[w] >> (rel & 63U)) & 1ULL) != 0;
    }

    if (codec == CodecType::kDgap) {
      uint32_t cur = first_doc;
      for (uint32_t i = 1; i < doc_count; ++i) {
        cur += detail::ReadVarint(ptr);
        if (cur >= target_doc) return cur == target_doc;
      }
      return false;
    }

    if (codec == CodecType::kSimdBp128) {
      uint32_t nblocks = 0;
      std::memcpy(&nblocks, ptr, 4);
      ptr += 4;
      uint32_t prev_max = first_doc;
      uint32_t decoded[128];
      uint32_t pos = 1;
      for (uint32_t blk = 0; blk < nblocks; ++blk) {
        uint32_t blk_max = 0;
        std::memcpy(&blk_max, ptr, 4);
        uint8_t b = ptr[4];
        ptr += 5;
        const size_t packed_len = static_cast<size_t>(b) * 16;
        if (target_doc <= blk_max) {
          detail::Unpack128AndPrefixSum(ptr, b, prev_max, decoded);
          return std::binary_search(decoded, decoded + 128, target_doc);
        }
        ptr += packed_len;
        prev_max = blk_max;
        pos += 128;
      }
      uint32_t cur = prev_max;
      for (; pos < doc_count; ++pos) {
        cur += detail::ReadVarint(ptr);
        if (cur >= target_doc) return cur == target_doc;
      }
    }
    return false;
  }
};

}  // namespace prismsearch
