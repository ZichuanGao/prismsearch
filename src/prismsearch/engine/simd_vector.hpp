#pragma once

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace prismsearch {

// Cross-platform SIMD uint8 inner product with linear dequantization folded into query terms.
inline float DotUint8SIMD(const float* q_scaled, float q_bias, const uint8_t* doc_u8, size_t dim) {
  size_t i = 0;
  float res = 0.0f;

#if defined(__AVX2__) && defined(__FMA__)
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  for (; i + 16 <= dim; i += 16) {
    __m128i u8_16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(doc_u8 + i));
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u8_16));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(u8_16, 8)));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_scaled + i), f0, s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_scaled + i + 8), f1, s1);
  }
  s0 = _mm256_add_ps(s0, s1);
  for (; i + 8 <= dim; i += 8) {
    __m128i u8_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(doc_u8 + i));
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(u8_8));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_scaled + i), f0, s0);
  }
  __m128 lo = _mm256_castps256_ps128(s0);
  __m128 hi = _mm256_extractf128_ps(s0, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  res = _mm_cvtss_f32(s);
#elif defined(__ARM_NEON) || defined(__aarch64__)
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  for (; i + 8 <= dim; i += 8) {
    uint8x8_t u8 = vld1_u8(doc_u8 + i);
    uint16x8_t u16 = vmovl_u8(u8);
    float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
    float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
    s0 = vfmaq_f32(s0, vld1q_f32(q_scaled + i), f0);
    s1 = vfmaq_f32(s1, vld1q_f32(q_scaled + i + 4), f1);
  }
  res = vaddvq_f32(vaddq_f32(s0, s1));
#else
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (; i + 4 <= dim; i += 4) {
    a0 += q_scaled[i] * static_cast<float>(doc_u8[i]);
    a1 += q_scaled[i + 1] * static_cast<float>(doc_u8[i + 1]);
    a2 += q_scaled[i + 2] * static_cast<float>(doc_u8[i + 2]);
    a3 += q_scaled[i + 3] * static_cast<float>(doc_u8[i + 3]);
  }
  res = (a0 + a1) + (a2 + a3);
#endif

  for (; i < dim; ++i) res += q_scaled[i] * static_cast<float>(doc_u8[i]);
  return res - q_bias;
}

inline float DotUint8AVX2(const float* q_scaled, float q_bias, const uint8_t* doc_u8, size_t dim) {
  return DotUint8SIMD(q_scaled, q_bias, doc_u8, dim);
}

inline float DotFP32SIMD(const float* a, const float* b, size_t dim) {
  size_t i = 0;
  float res = 0.0f;

#if defined(__AVX2__) && defined(__FMA__)
  __m256 s0 = _mm256_setzero_ps();
  __m256 s1 = _mm256_setzero_ps();
  for (; i + 16 <= dim; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  s0 = _mm256_add_ps(s0, s1);
  for (; i + 8 <= dim; i += 8) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  }
  __m128 lo = _mm256_castps256_ps128(s0);
  __m128 hi = _mm256_extractf128_ps(s0, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  res = _mm_cvtss_f32(s);
#elif defined(__ARM_NEON) || defined(__aarch64__)
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  for (; i + 8 <= dim; i += 8) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  res = vaddvq_f32(vaddq_f32(s0, s1));
#else
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (; i + 4 <= dim; i += 4) {
    a0 += a[i] * b[i];
    a1 += a[i + 1] * b[i + 1];
    a2 += a[i + 2] * b[i + 2];
    a3 += a[i + 3] * b[i + 3];
  }
  res = (a0 + a1) + (a2 + a3);
#endif

  for (; i < dim; ++i) res += a[i] * b[i];
  return res;
}

inline float DotFP32AVX2(const float* a, const float* b, size_t dim) {
  return DotFP32SIMD(a, b, dim);
}

inline void QuantizeFP32ToUint8(const float* fp, uint8_t* u8, size_t dim) {
  for (size_t j = 0; j < dim; ++j) {
    float c = std::max(-1.0f, std::min(1.0f, fp[j]));
    u8[j] = static_cast<uint8_t>(std::lround((c + 1.0f) * 0.5f * 255.0f));
  }
}

inline void BuildIvfClustersUint8(const std::vector<uint8_t>& vec_u8, size_t n_docs, size_t vec_dim,
                                  size_t ivf_nlist_target, size_t& ivf_nlist_eff,
                                  std::vector<float>& centroids,
                                  std::vector<std::vector<uint32_t>>& ivf_lists) {
  if (n_docs == 0 || vec_dim == 0) {
    ivf_nlist_eff = 0;
    centroids.clear();
    ivf_lists.clear();
    return;
  }
  const size_t nl = std::min(ivf_nlist_target, std::max<size_t>(1, n_docs / 64));
  ivf_nlist_eff = nl;
  centroids.assign(nl * vec_dim, 0.0f);
  ivf_lists.assign(nl, {});

  std::mt19937 rng(2025);
  for (size_t c = 0; c < nl; ++c) {
    size_t pick = rng() % n_docs;
    for (size_t j = 0; j < vec_dim; ++j) {
      centroids[c * vec_dim + j] = (static_cast<float>(vec_u8[pick * vec_dim + j]) / 255.0f) * 2.0f - 1.0f;
    }
  }

  std::vector<float> c_scaled(nl * vec_dim);
  std::vector<float> c_bias(nl, 0.0f);
  std::vector<uint32_t> assign(n_docs, 0);

  for (int iter = 0; iter < 2; ++iter) {
    for (size_t c = 0; c < nl; ++c) {
      float b = 0.0f;
      for (size_t j = 0; j < vec_dim; ++j) {
        c_scaled[c * vec_dim + j] = centroids[c * vec_dim + j] * (2.0f / 255.0f);
        b += centroids[c * vec_dim + j];
      }
      c_bias[c] = b;
    }
    std::vector<float> new_c(nl * vec_dim, 0.0f);
    std::vector<uint32_t> cnt(nl, 0);
    for (size_t i = 0; i < n_docs; ++i) {
      float best = -1e9f;
      uint32_t bc = 0;
      const uint8_t* dv = &vec_u8[i * vec_dim];
      for (size_t c = 0; c < nl; ++c) {
        float s = DotUint8SIMD(&c_scaled[c * vec_dim], c_bias[c], dv, vec_dim);
        if (s > best) {
          best = s;
          bc = static_cast<uint32_t>(c);
        }
      }
      assign[i] = bc;
      cnt[bc]++;
      for (size_t j = 0; j < vec_dim; ++j) {
        new_c[bc * vec_dim + j] += (static_cast<float>(dv[j]) / 255.0f) * 2.0f - 1.0f;
      }
    }
    for (size_t c = 0; c < nl; ++c) {
      if (cnt[c] > 0) {
        float norm = std::sqrt(DotFP32SIMD(&new_c[c * vec_dim], &new_c[c * vec_dim], vec_dim));
        if (norm > 1e-8f) {
          for (size_t j = 0; j < vec_dim; ++j) {
            centroids[c * vec_dim + j] = new_c[c * vec_dim + j] / norm;
          }
        }
      }
    }
  }
  for (size_t i = 0; i < n_docs; ++i) {
    ivf_lists[assign[i]].push_back(static_cast<uint32_t>(i));
  }
}

}  // namespace prismsearch
