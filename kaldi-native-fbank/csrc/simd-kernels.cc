// kaldi-native-fbank/csrc/simd-kernels.cc
//
// Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
// Copyright      2026  Kaspter Ju
//
// The scalar branches are taken from feature-window.cc,
// feature-functions.cc, mel-computations.cc and kaldi-math.cc of this
// project and keep their original form.

#include "kaldi-native-fbank/csrc/simd-kernels.h"

#include <cmath>

namespace knf {
namespace {

#if KNF_USE_NEON

/// Sum the four lanes of a NEON vector.
///
/// aarch64 has a horizontal add instruction; armv7 needs the pairwise form.
inline float HorizontalSum(float32x4_t v) {
#if defined(__aarch64__) || defined(_M_ARM64)
  return vaddvq_f32(v);
#else
  float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
  s = vpadd_f32(s, s);
  return vget_lane_f32(s, 0);
#endif
}

/// Accumulate `a[i] * b[i]` into two four-lane accumulators, in blocks of
/// eight and then four elements.
///
/// @return The number of elements consumed. The caller handles the remaining
///         `n % 4` elements with a scalar loop, because folding them into the
///         vector accumulators would need a masked load.
inline int32_t AccumulateProduct(const float *a, const float *b, int32_t n,
                                 float32x4_t *s0, float32x4_t *s1) {
  int32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    *s0 = vmlaq_f32(*s0, vld1q_f32(a + i), vld1q_f32(b + i));
    *s1 = vmlaq_f32(*s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  for (; i + 4 <= n; i += 4) {
    *s0 = vmlaq_f32(*s0, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  return i;
}

/// Accumulate `a[i]` into two four-lane accumulators, with the same blocking
/// as AccumulateProduct().
inline int32_t AccumulateSum(const float *a, int32_t n, float32x4_t *s0,
                             float32x4_t *s1) {
  int32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    *s0 = vaddq_f32(*s0, vld1q_f32(a + i));
    *s1 = vaddq_f32(*s1, vld1q_f32(a + i + 4));
  }
  for (; i + 4 <= n; i += 4) {
    *s0 = vaddq_f32(*s0, vld1q_f32(a + i));
  }
  return i;
}

#endif  // KNF_USE_NEON

}  // namespace

float VecInnerProduct(const float *a, const float *b, int32_t n) {
#if KNF_USE_NEON
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);

  int32_t i = AccumulateProduct(a, b, n, &s0, &s1);

  float sum = HorizontalSum(vaddq_f32(s0, s1));
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
#else
  float sum = 0;
  for (int32_t i = 0; i != n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
#endif
}

void VecRemoveDcOffset(float *d, int32_t n) {
#if KNF_USE_NEON
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);

  int32_t i = AccumulateSum(d, n, &s0, &s1);

  float sum = HorizontalSum(vaddq_f32(s0, s1));
  for (; i < n; ++i) {
    sum += d[i];
  }

  const float mean = sum / n;
  const float32x4_t mean_v = vdupq_n_f32(mean);

  i = 0;
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(d + i, vsubq_f32(vld1q_f32(d + i), mean_v));
  }
  for (; i < n; ++i) {
    d[i] -= mean;
  }
#else
  float sum = 0;
  for (int32_t i = 0; i != n; ++i) {
    sum += d[i];
  }

  float mean = sum / n;

  for (int32_t i = 0; i != n; ++i) {
    d[i] -= mean;
  }
#endif
}

void VecPreemphasize(float *d, int32_t n, float coeff) {
  if (n <= 0) {
    return;
  }

  int32_t i = n - 1;
#if KNF_USE_NEON
  // Walk backwards so that d[i - 1] is still the unfiltered input when it is
  // read, exactly like the scalar loop below.
  const float32x4_t c = vdupq_n_f32(coeff);
  for (; i >= 4; i -= 4) {
    float32x4_t cur = vld1q_f32(d + i - 3);
    float32x4_t prev = vld1q_f32(d + i - 4);
    vst1q_f32(d + i - 3, vmlsq_f32(cur, prev, c));
  }
#endif

  for (; i >= 1; --i) {
    d[i] -= coeff * d[i - 1];
  }
  d[0] -= coeff * d[0];
}

void VecMulAssign(float *d, const float *w, int32_t n) {
  int32_t i = 0;
#if KNF_USE_NEON
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), vld1q_f32(w + i)));
  }
#endif

  for (; i < n; ++i) {
    d[i] *= w[i];
  }
}

void VecPowerSpectrum(float *p, int32_t half_dim) {
  if (half_dim < 1) {
    return;
  }

  const float first_energy = p[0] * p[0];
  const float last_energy = p[1] * p[1];

  int32_t i = 1;
#if KNF_USE_NEON
  // Bins 1..3 are handled one by one: a four-bin block writes [i, i + 3] but
  // reads from 2 * i, and those ranges overlap unless i >= 4.
  for (; i < 4 && i < half_dim; ++i) {
    const float re = p[2 * i];
    const float im = p[2 * i + 1];
    p[i] = re * re + im * im;
  }

  for (; i + 4 <= half_dim; i += 4) {
    float32x4x2_t c = vld2q_f32(p + 2 * i);
    float32x4_t power =
        vmlaq_f32(vmulq_f32(c.val[0], c.val[0]), c.val[1], c.val[1]);
    vst1q_f32(p + i, power);
  }
#endif

  for (; i < half_dim; ++i) {
    const float real = p[i * 2];
    const float im = p[i * 2 + 1];
    p[i] = real * real + im * im;
  }

  p[0] = first_energy;
  p[half_dim] = last_energy;
}

void VecSqrt(float *p, int32_t n) {
  int32_t i = 0;
#if KNF_USE_NEON && (defined(__aarch64__) || defined(_M_ARM64) || \
                     defined(KNF_NEON_HAVE_VSQRT))
  // vsqrtq_f32 is an AArch64 instruction; 32-bit NEON has no vector square
  // root, so armv7 keeps the scalar loop below unless the caller vouches for
  // one (the x86 translation shim used for benchmarking does).
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(p + i, vsqrtq_f32(vld1q_f32(p + i)));
  }
#endif

  for (; i < n; ++i) {
    p[i] = std::sqrt(p[i]);
  }
}

float VecMelEnergy(const float *power, const float *weights, int32_t n) {
#if KNF_USE_NEON
  // A triangular filter of a typical 80-bin / 512-point setup is only about
  // five taps wide; below eight taps the horizontal reduction costs more than
  // it saves.
  if (n < 8) {
    float energy = 0;
    for (int32_t k = 0; k != n; ++k) {
      energy += weights[k] * power[k];
    }
    return energy;
  }

  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);

  int32_t i = AccumulateProduct(weights, power, n, &s0, &s1);

  float energy = HorizontalSum(vaddq_f32(s0, s1));
  for (; i < n; ++i) {
    energy += weights[i] * power[i];
  }
  return energy;
#else
  float energy = 0;
  for (int32_t k = 0; k != n; ++k) {
    energy += weights[k] * power[k];
  }
  return energy;
#endif
}

}  // namespace knf
