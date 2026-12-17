// kaldi-native-fbank/csrc/simd-rfft.cc
//
// Copyright      2026  Kaspter Ju

#include "kaldi-native-fbank/csrc/simd-rfft.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "kaldi-native-fbank/csrc/kaldi-math.h"
#include "kaldi-native-fbank/csrc/macros.h"

namespace knf {

#if KNF_USE_NEON

namespace {

/// Reverse the order of the four lanes.
inline float32x4_t Reverse4(float32x4_t v) {
  float32x4_t r = vrev64q_f32(v);
  return vcombine_f32(vget_high_f32(r), vget_low_f32(r));
}

/// Number of set bits, to check that n is a power of two.
inline bool IsPowerOfTwo(int32_t n) { return n > 0 && (n & (n - 1)) == 0; }

}  // namespace

bool SimdRfft::IsSupported(int32_t n) { return IsPowerOfTwo(n) && n >= 8; }

SimdRfft::SimdRfft(int32_t n, bool inverse) : n_(n), inverse_(inverse) {
  if (!IsSupported(n)) {
    KNF_LOGE("SimdRfft needs a power-of-two n >= 8. Given: %d", n);
    throw std::invalid_argument("unsupported size for SimdRfft");
  }

  m_ = n_ / 2;

  const double sign = inverse_ ? 1.0 : -1.0;

  // One twiddle block per stage: stage s has l = m >> s and l / 2 twiddles.
  int32_t num_stages = 0;
  for (int32_t l = m_; l >= 2; l >>= 1) {
    ++num_stages;
  }

  tw_offset_.resize(num_stages + 1);
  int32_t total = 0;
  for (int32_t s = 0; s < num_stages; ++s) {
    tw_offset_[s] = total;
    total += m_ >> (s + 1);
  }
  tw_offset_[num_stages] = total;

  tw_re_.resize(total);
  tw_im_.resize(total);
  for (int32_t s = 0; s < num_stages; ++s) {
    const int32_t l = m_ >> s;
    const int32_t l2 = l / 2;
    float *wr = tw_re_.data() + tw_offset_[s];
    float *wi = tw_im_.data() + tw_offset_[s];
    for (int32_t j = 0; j < l2; ++j) {
      const double phase = sign * M_2PI * j / l;
      wr[j] = static_cast<float>(std::cos(phase));
      wi[j] = static_cast<float>(std::sin(phase));
    }
  }

  // W_n^k = exp(-2i*pi*k/n), k in [0, m_]: the untangling step always works
  // with the forward twiddle, whatever the direction of this object.
  sp_re_.resize(m_ + 1);
  sp_im_.resize(m_ + 1);
  for (int32_t k = 0; k <= m_; ++k) {
    const double phase = -M_2PI * k / n_;
    sp_re_[k] = static_cast<float>(std::cos(phase));
    sp_im_[k] = static_cast<float>(std::sin(phase));
  }

  buf_re_.resize(m_);
  buf_im_.resize(m_);
  tmp_re_.resize(m_);
  tmp_im_.resize(m_);
}

void SimdRfft::Compute(float *in_out) {
  float *re = buf_re_.data();
  float *im = buf_im_.data();

  if (!inverse_) {
    // z_j = x_{2j} + i * x_{2j+1}
    int32_t j = 0;
    for (; j + 4 <= m_; j += 4) {
      float32x4x2_t v = vld2q_f32(in_out + 2 * j);
      vst1q_f32(re + j, v.val[0]);
      vst1q_f32(im + j, v.val[1]);
    }
    for (; j < m_; ++j) {
      re[j] = in_out[2 * j];
      im[j] = in_out[2 * j + 1];
    }

    ComplexFft(re, im);
    SplitForward(re, im, in_out);
  } else {
    SplitInverse(in_out, re, im);

    ComplexFft(re, im);

    int32_t j = 0;
    for (; j + 4 <= m_; j += 4) {
      float32x4x2_t v;
      v.val[0] = vld1q_f32(re + j);
      v.val[1] = vld1q_f32(im + j);
      vst2q_f32(in_out + 2 * j, v);
    }
    for (; j < m_; ++j) {
      in_out[2 * j] = re[j];
      in_out[2 * j + 1] = im[j];
    }
  }
}

void SimdRfft::ComplexFft(float *re, float *im) {
  float *xr = re;
  float *xi = im;
  float *yr = tmp_re_.data();
  float *yi = tmp_im_.data();

  int32_t l = m_;
  int32_t mm = 1;
  int32_t stage = 0;

  // The first two stages keep their blocks contiguous and the mm == 1 one
  // has a loop of its own, so fusing them buys nothing: run them as radix-2.
  while (mm < 4 && mm < m_) {
    const float *wr = tw_re_.data() + tw_offset_[stage];
    const float *wi = tw_im_.data() + tw_offset_[stage];
    if (mm == 1) {
      StageFirst(xr, xi, yr, yi, l, wr, wi);
    } else {
      StageGeneral(xr, xi, yr, yi, l, mm, wr, wi);
    }
    std::swap(xr, yr);
    std::swap(xi, yi);
    l >>= 1;
    mm <<= 1;
    ++stage;
  }

  // From here the blocks are wide enough to be worth a radix-4 pass: the
  // arithmetic is the same as two radix-2 stages, the traffic is halved.
  while (mm <= m_ / 4) {
    const float *wr = tw_re_.data() + tw_offset_[stage];
    const float *wi = tw_im_.data() + tw_offset_[stage];
    Stage4(xr, xi, yr, yi, l, mm, wr, wi);
    std::swap(xr, yr);
    std::swap(xi, yi);
    l >>= 2;
    mm <<= 2;
    stage += 2;
  }

  // An odd number of stages leaves at most one radix-2 stage behind.
  while (mm < m_) {
    const float *wr = tw_re_.data() + tw_offset_[stage];
    const float *wi = tw_im_.data() + tw_offset_[stage];
    StageGeneral(xr, xi, yr, yi, l, mm, wr, wi);
    std::swap(xr, yr);
    std::swap(xi, yi);
    l >>= 1;
    mm <<= 1;
    ++stage;
  }

  if (xr != re) {
    std::copy(xr, xr + m_, re);
    std::copy(xi, xi + m_, im);
  }
}

void SimdRfft::StageFirst(float *xr, float *xi, float *yr, float *yi, int32_t l,
                          const float *wr, const float *wi) const {
  // buf[k + mm * j] with mm == 1, so the inputs are y[j] = x[j] and
  // y[j + l2] = x[j + l2], and the outputs land at 2 * j and 2 * j + 1.
  const int32_t l2 = l / 2;

  int32_t j = 0;
  for (; j + 4 <= l2; j += 4) {
    float32x4_t ar = vld1q_f32(xr + j);
    float32x4_t ai = vld1q_f32(xi + j);
    float32x4_t br = vld1q_f32(xr + j + l2);
    float32x4_t bi = vld1q_f32(xi + j + l2);

    float32x4_t sr = vaddq_f32(ar, br);
    float32x4_t si = vaddq_f32(ai, bi);
    float32x4_t dr = vsubq_f32(ar, br);
    float32x4_t di = vsubq_f32(ai, bi);

    float32x4_t wrv = vld1q_f32(wr + j);
    float32x4_t wiv = vld1q_f32(wi + j);
    float32x4_t pr = vmlsq_f32(vmulq_f32(dr, wrv), di, wiv);
    float32x4_t pi = vmlaq_f32(vmulq_f32(dr, wiv), di, wrv);

    float32x4x2_t os;
    os.val[0] = sr;
    os.val[1] = pr;
    vst2q_f32(yr + 2 * j, os);

    os.val[0] = si;
    os.val[1] = pi;
    vst2q_f32(yi + 2 * j, os);
  }

  for (; j < l2; ++j) {
    const float ar = xr[j];
    const float ai = xi[j];
    const float br = xr[j + l2];
    const float bi = xi[j + l2];
    const float wrj = wr[j];
    const float wij = wi[j];

    const float dr = ar - br;
    const float di = ai - bi;

    yr[2 * j] = ar + br;
    yi[2 * j] = ai + bi;
    yr[2 * j + 1] = dr * wrj - di * wij;
    yi[2 * j + 1] = dr * wij + di * wrj;
  }
}

void SimdRfft::StageGeneral(float *xr, float *xi, float *yr, float *yi,
                            int32_t l, int32_t mm, const float *wr,
                            const float *wi) const {
  const int32_t l2 = l / 2;

  for (int32_t j = 0; j < l2; ++j) {
    const float wrj = wr[j];
    const float wij = wi[j];
    const float32x4_t wrv = vdupq_n_f32(wrj);
    const float32x4_t wiv = vdupq_n_f32(wij);

    const float *ar = xr + mm * j;
    const float *ai = xi + mm * j;
    const float *br = xr + mm * (j + l2);
    const float *bi = xi + mm * (j + l2);

    float *sr = yr + mm * 2 * j;
    float *si = yi + mm * 2 * j;

    int32_t k = 0;
    for (; k + 4 <= mm; k += 4) {
      float32x4_t a_r = vld1q_f32(ar + k);
      float32x4_t a_i = vld1q_f32(ai + k);
      float32x4_t b_r = vld1q_f32(br + k);
      float32x4_t b_i = vld1q_f32(bi + k);

      float32x4_t d_r = vsubq_f32(a_r, b_r);
      float32x4_t d_i = vsubq_f32(a_i, b_i);

      vst1q_f32(sr + k, vaddq_f32(a_r, b_r));
      vst1q_f32(si + k, vaddq_f32(a_i, b_i));
      vst1q_f32(sr + mm + k, vmlsq_f32(vmulq_f32(d_r, wrv), d_i, wiv));
      vst1q_f32(si + mm + k, vmlaq_f32(vmulq_f32(d_r, wiv), d_i, wrv));
    }

    for (; k < mm; ++k) {
      const float a_r = ar[k];
      const float a_i = ai[k];
      const float b_r = br[k];
      const float b_i = bi[k];
      const float d_r = a_r - b_r;
      const float d_i = a_i - b_i;

      sr[k] = a_r + b_r;
      si[k] = a_i + b_i;
      sr[mm + k] = d_r * wrj - d_i * wij;
      si[mm + k] = d_r * wij + d_i * wrj;
    }
  }
}

void SimdRfft::Stage4(float *xr, float *xi, float *yr, float *yi, int32_t l,
                      int32_t mm, const float *wr, const float *wi) const {
  // Two radix-2 stages folded into one pass. The blocks j, j + l/4,
  // j + l/2 and j + 3l/4 are combined into the output blocks
  // 4 * mm * j + {0, 1, 2, 3} * mm, so each element is read and written
  // once instead of twice. The twiddles are W_l^j, W_l^{2j} and W_l^{3j}:
  // the first two live in the table of this stage, the third is their
  // product, which costs one product per j and no extra memory.
  const int32_t l2 = l / 2;
  const int32_t l4 = l / 4;

  // rot = W_l^{l/4} is -i for the forward transform and +i for the inverse.
  const float rsign = inverse_ ? -1.0f : 1.0f;

  for (int32_t j = 0; j < l4; ++j) {
    const float w1r = wr[j];
    const float w1i = wi[j];
    const float w2r = wr[2 * j];
    const float w2i = wi[2 * j];
    const float w3r = w1r * w2r - w1i * w2i;
    const float w3i = w1r * w2i + w1i * w2r;

    const float32x4_t w1rv = vdupq_n_f32(w1r);
    const float32x4_t w1iv = vdupq_n_f32(w1i);
    const float32x4_t w2rv = vdupq_n_f32(w2r);
    const float32x4_t w2iv = vdupq_n_f32(w2i);
    const float32x4_t w3rv = vdupq_n_f32(w3r);
    const float32x4_t w3iv = vdupq_n_f32(w3i);

    const float *a0r = xr + mm * j;
    const float *a0i = xi + mm * j;
    const float *a1r = xr + mm * (j + l4);
    const float *a1i = xi + mm * (j + l4);
    const float *a2r = xr + mm * (j + l2);
    const float *a2i = xi + mm * (j + l2);
    const float *a3r = xr + mm * (j + 3 * l4);
    const float *a3i = xi + mm * (j + 3 * l4);

    float *o0r = yr + 4 * mm * j;
    float *o0i = yi + 4 * mm * j;
    float *o1r = o0r + mm;
    float *o1i = o0i + mm;
    float *o2r = o1r + mm;
    float *o2i = o1i + mm;
    float *o3r = o2r + mm;
    float *o3i = o2i + mm;

    int32_t k = 0;
    for (; k + 4 <= mm; k += 4) {
      const float32x4_t a0_r = vld1q_f32(a0r + k);
      const float32x4_t a0_i = vld1q_f32(a0i + k);
      const float32x4_t a1_r = vld1q_f32(a1r + k);
      const float32x4_t a1_i = vld1q_f32(a1i + k);
      const float32x4_t a2_r = vld1q_f32(a2r + k);
      const float32x4_t a2_i = vld1q_f32(a2i + k);
      const float32x4_t a3_r = vld1q_f32(a3r + k);
      const float32x4_t a3_i = vld1q_f32(a3i + k);

      const float32x4_t u0r = vaddq_f32(a0_r, a2_r);
      const float32x4_t u0i = vaddq_f32(a0_i, a2_i);
      const float32x4_t v0r = vsubq_f32(a0_r, a2_r);
      const float32x4_t v0i = vsubq_f32(a0_i, a2_i);
      const float32x4_t u1r = vaddq_f32(a1_r, a3_r);
      const float32x4_t u1i = vaddq_f32(a1_i, a3_i);
      const float32x4_t v1r = vsubq_f32(a1_r, a3_r);
      const float32x4_t v1i = vsubq_f32(a1_i, a3_i);

      const float32x4_t s_r = vmulq_n_f32(v1i, rsign);
      const float32x4_t s_i = vmulq_n_f32(vnegq_f32(v1r), rsign);

      const float32x4_t pr = vaddq_f32(v0r, s_r);
      const float32x4_t pi = vaddq_f32(v0i, s_i);
      const float32x4_t qr = vsubq_f32(v0r, s_r);
      const float32x4_t qi = vsubq_f32(v0i, s_i);
      const float32x4_t dr = vsubq_f32(u0r, u1r);
      const float32x4_t di = vsubq_f32(u0i, u1i);

      vst1q_f32(o0r + k, vaddq_f32(u0r, u1r));
      vst1q_f32(o0i + k, vaddq_f32(u0i, u1i));
      vst1q_f32(o1r + k, vmlsq_f32(vmulq_f32(pr, w1rv), pi, w1iv));
      vst1q_f32(o1i + k, vmlaq_f32(vmulq_f32(pr, w1iv), pi, w1rv));
      vst1q_f32(o2r + k, vmlsq_f32(vmulq_f32(dr, w2rv), di, w2iv));
      vst1q_f32(o2i + k, vmlaq_f32(vmulq_f32(dr, w2iv), di, w2rv));
      vst1q_f32(o3r + k, vmlsq_f32(vmulq_f32(qr, w3rv), qi, w3iv));
      vst1q_f32(o3i + k, vmlaq_f32(vmulq_f32(qr, w3iv), qi, w3rv));
    }

    for (; k < mm; ++k) {
      const float a0_r = a0r[k];
      const float a0_i = a0i[k];
      const float a1_r = a1r[k];
      const float a1_i = a1i[k];
      const float a2_r = a2r[k];
      const float a2_i = a2i[k];
      const float a3_r = a3r[k];
      const float a3_i = a3i[k];

      const float u0r = a0_r + a2_r;
      const float u0i = a0_i + a2_i;
      const float v0r = a0_r - a2_r;
      const float v0i = a0_i - a2_i;
      const float u1r = a1_r + a3_r;
      const float u1i = a1_i + a3_i;
      const float v1r = a1_r - a3_r;
      const float v1i = a1_i - a3_i;

      const float s_r = rsign * v1i;
      const float s_i = -rsign * v1r;
      const float pr = v0r + s_r;
      const float pi = v0i + s_i;
      const float qr = v0r - s_r;
      const float qi = v0i - s_i;
      const float dr = u0r - u1r;
      const float di = u0i - u1i;

      o0r[k] = u0r + u1r;
      o0i[k] = u0i + u1i;
      o1r[k] = pr * w1r - pi * w1i;
      o1i[k] = pr * w1i + pi * w1r;
      o2r[k] = dr * w2r - di * w2i;
      o2i[k] = dr * w2i + di * w2r;
      o3r[k] = qr * w3r - qi * w3i;
      o3i[k] = qr * w3i + qi * w3r;
    }
  }
}

void SimdRfft::SplitForward(const float *re, const float *im,
                            float *out) const {
  // out[0] and out[1] are the DC and the Nyquist bins, where Z[0] = E[0] +
  // i * O[0] with both E[0] and O[0] real.
  const float z0r = re[0];
  const float z0i = im[0];
  out[0] = z0r + z0i;
  out[1] = z0r - z0i;

  const int32_t m = m_;

  // out[2k], out[2k+1] = E[k] + W^k * O[k] with
  //   E[k] = (Z[k] + conj(Z[m-k])) / 2
  //   O[k] = -i * (Z[k] - conj(Z[m-k])) / 2
  int32_t k = 1;
  for (; k + 4 <= m; k += 4) {
    float32x4_t zr = vld1q_f32(re + k);
    float32x4_t zi = vld1q_f32(im + k);

    // conj(Z[m-k]) for the four consecutive k, i.e. a reversed load.
    float32x4_t cr = Reverse4(vld1q_f32(re + (m - k - 3)));
    float32x4_t ci = Reverse4(vld1q_f32(im + (m - k - 3)));

    const float32x4_t half = vdupq_n_f32(0.5f);
    float32x4_t er = vmulq_f32(vaddq_f32(zr, cr), half);
    float32x4_t ei = vmulq_f32(vsubq_f32(zi, ci), half);
    float32x4_t orr = vmulq_f32(vaddq_f32(zi, ci), half);
    float32x4_t oi = vmulq_f32(vsubq_f32(cr, zr), half);

    float32x4_t wrv = vld1q_f32(sp_re_.data() + k);
    float32x4_t wiv = vld1q_f32(sp_im_.data() + k);

    float32x4_t xr = vmlsq_f32(vmlaq_f32(er, wrv, orr), wiv, oi);
    float32x4_t xi = vmlaq_f32(vmlaq_f32(ei, wrv, oi), wiv, orr);

    float32x4x2_t os;
    os.val[0] = xr;
    os.val[1] = xi;
    vst2q_f32(out + 2 * k, os);
  }

  for (; k < m; ++k) {
    const float zr = re[k];
    const float zi = im[k];
    const float cr = re[m - k];
    const float ci = -im[m - k];

    const float er = 0.5f * (zr + cr);
    const float ei = 0.5f * (zi + ci);
    const float orr = 0.5f * (zi - ci);
    const float oi = 0.5f * (cr - zr);

    const float wr = sp_re_[k];
    const float wi = sp_im_[k];

    out[2 * k] = er + wr * orr - wi * oi;
    out[2 * k + 1] = ei + wr * oi + wi * orr;
  }
}

void SimdRfft::SplitInverse(const float *in, float *re, float *im) const {
  // Invert the untangling of SplitForward(), keeping the same factor 2 so
  // that the unnormalized inverse matches kiss_fftri():
  //   Z[k] = X[k] + conj(X[m-k]) + i * (X[k] - conj(X[m-k])) * conj(W^k)
  const float x0 = in[0];
  const float xm = in[1];
  re[0] = x0 + xm;
  im[0] = x0 - xm;

  const int32_t m = m_;

  int32_t k = 1;
  for (; k + 4 <= m; k += 4) {
    float32x4x2_t v = vld2q_f32(in + 2 * k);
    float32x4_t xr = v.val[0];
    float32x4_t xi = v.val[1];

    float32x4x2_t c = vld2q_f32(in + 2 * (m - k - 3));
    float32x4_t cr = Reverse4(c.val[0]);
    float32x4_t ci = Reverse4(c.val[1]);

    float32x4_t e2r = vaddq_f32(xr, cr);
    float32x4_t e2i = vsubq_f32(xi, ci);
    float32x4_t dr = vsubq_f32(xr, cr);
    float32x4_t di = vaddq_f32(xi, ci);

    // Q = (dr + i * di) * conj(W^k), then Z = E2 + i * Q.
    float32x4_t wrv = vld1q_f32(sp_re_.data() + k);
    float32x4_t wiv = vnegq_f32(vld1q_f32(sp_im_.data() + k));

    float32x4_t qr = vmlsq_f32(vmulq_f32(dr, wrv), di, wiv);
    float32x4_t qi = vmlaq_f32(vmulq_f32(dr, wiv), di, wrv);

    vst1q_f32(re + k, vsubq_f32(e2r, qi));
    vst1q_f32(im + k, vaddq_f32(e2i, qr));
  }

  for (; k < m; ++k) {
    const float xr = in[2 * k];
    const float xi = in[2 * k + 1];
    const float cr = in[2 * (m - k)];
    const float ci = -in[2 * (m - k) + 1];

    const float e2r = xr + cr;
    const float e2i = xi + ci;
    const float dr = xr - cr;
    const float di = xi - ci;

    const float wr = sp_re_[k];
    const float wi = -sp_im_[k];

    const float qr = dr * wr - di * wi;
    const float qi = dr * wi + di * wr;

    re[k] = e2r - qi;
    im[k] = e2i + qr;
  }
}

#else  // KNF_USE_NEON

bool SimdRfft::IsSupported(int32_t n) {
  (void)n;
  return false;
}

SimdRfft::SimdRfft(int32_t n, bool inverse) : n_(n), inverse_(inverse) {
  KNF_LOGE("SimdRfft is not available: this build has no NEON support");
  throw std::invalid_argument("SimdRfft requires NEON");
}

void SimdRfft::Compute(float *in_out) { (void)in_out; }

void SimdRfft::ComplexFft(float *re, float *im) {
  (void)re;
  (void)im;
}

void SimdRfft::StageFirst(float *xr, float *xi, float *yr, float *yi, int32_t l,
                          const float *wr, const float *wi) const {
  (void)xr;
  (void)xi;
  (void)yr;
  (void)yi;
  (void)l;
  (void)wr;
  (void)wi;
}

void SimdRfft::StageGeneral(float *xr, float *xi, float *yr, float *yi,
                            int32_t l, int32_t mm, const float *wr,
                            const float *wi) const {
  (void)xr;
  (void)xi;
  (void)yr;
  (void)yi;
  (void)l;
  (void)mm;
  (void)wr;
  (void)wi;
}

void SimdRfft::Stage4(float *xr, float *xi, float *yr, float *yi, int32_t l,
                      int32_t mm, const float *wr, const float *wi) const {
  (void)xr;
  (void)xi;
  (void)yr;
  (void)yi;
  (void)l;
  (void)mm;
  (void)wr;
  (void)wi;
}

void SimdRfft::SplitForward(const float *re, const float *im,
                            float *out) const {
  (void)re;
  (void)im;
  (void)out;
}

void SimdRfft::SplitInverse(const float *in, float *re, float *im) const {
  (void)in;
  (void)re;
  (void)im;
}

#endif  // KNF_USE_NEON

}  // namespace knf
