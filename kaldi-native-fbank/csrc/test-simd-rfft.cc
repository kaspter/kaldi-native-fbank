// kaldi-native-fbank/csrc/test-simd-rfft.cc
//
// Copyright      2026  Xiaomi Corporation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/rfft.h"
#include "kaldi-native-fbank/csrc/simd-rfft.h"

namespace knf {

namespace {

std::vector<float> RandomSignal(int32_t n, uint32_t seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> x(n);
  for (int32_t i = 0; i < n; ++i) {
    x[i] = dist(gen);
  }
  return x;
}

/// Direct evaluation of the transform documented in rfft.h, in double
/// precision. Slow, but independent of every FFT in the tree, so it can be
/// used as the oracle for the NEON implementation.
void NaiveRfft(const std::vector<float> &x, std::vector<double> *re,
               std::vector<double> *im) {
  const int32_t n = static_cast<int32_t>(x.size());
  const int32_t m = n / 2;

  re->assign(m + 1, 0.0);
  im->assign(m + 1, 0.0);

  for (int32_t k = 0; k <= m; ++k) {
    double sr = 0.0;
    double si = 0.0;
    for (int32_t j = 0; j < n; ++j) {
      const double phase = -2.0 * M_PI * k * j / n;
      sr += x[j] * std::cos(phase);
      si += x[j] * std::sin(phase);
    }
    (*re)[k] = sr;
    (*im)[k] = si;
  }
}

/// Compare the packed layout produced by Rfft / SimdRfft with the naive
/// reference. The tolerance is relative to the largest magnitude in the
/// spectrum, which is what a float accumulation of n terms can be held to.
void ExpectSpectrumNear(const std::vector<float> &packed,
                        const std::vector<double> &re,
                        const std::vector<double> &im, double tolerance) {
  const int32_t m = static_cast<int32_t>(re.size()) - 1;

  double scale = 0.0;
  for (int32_t k = 0; k <= m; ++k) {
    scale = std::max(scale, std::fabs(re[k]));
    scale = std::max(scale, std::fabs(im[k]));
  }
  scale = std::max(scale, 1.0);

  EXPECT_NEAR(packed[0], re[0], tolerance * scale);
  EXPECT_NEAR(packed[1], re[m], tolerance * scale);
  for (int32_t k = 1; k < m; ++k) {
    EXPECT_NEAR(packed[2 * k], re[k], tolerance * scale) << "k = " << k;
    EXPECT_NEAR(packed[2 * k + 1], im[k], tolerance * scale) << "k = " << k;
  }
}

}  // namespace

TEST(SimdRfft, SupportedSizes) {
  if (!SimdUsesNeon()) {
    GTEST_SKIP() << "no NEON in this build";
  }

  EXPECT_FALSE(SimdRfft::IsSupported(0));
  EXPECT_FALSE(SimdRfft::IsSupported(2));
  EXPECT_FALSE(SimdRfft::IsSupported(4));
  EXPECT_FALSE(SimdRfft::IsSupported(6));
  EXPECT_FALSE(SimdRfft::IsSupported(400));
  EXPECT_FALSE(SimdRfft::IsSupported(1000));

  EXPECT_TRUE(SimdRfft::IsSupported(8));
  EXPECT_TRUE(SimdRfft::IsSupported(512));
  EXPECT_TRUE(SimdRfft::IsSupported(4096));
}

TEST(SimdRfft, ForwardMatchesNaiveDft) {
  if (!SimdRfft::IsSupported(8)) {
    GTEST_SKIP() << "no NEON in this build";
  }

  for (int32_t n = 8; n <= 2048; n *= 2) {
    std::vector<float> original = RandomSignal(n, 101 + n);
    std::vector<float> actual = original;

    SimdRfft fft(n);
    fft.Compute(actual.data());

    std::vector<double> re;
    std::vector<double> im;
    NaiveRfft(original, &re, &im);

    ExpectSpectrumNear(actual, re, im, 2e-5);
  }
}

TEST(SimdRfft, ForwardOnKnownSignal) {
  if (!SimdRfft::IsSupported(8)) {
    GTEST_SKIP() << "no NEON in this build";
  }

  // Same vector as in test-rfft.cc, so the two implementations can be
  // compared on the exact same input.
  std::vector<float> d = {1, -1, 3, 8, 20, 6, 0, 2};

  SimdRfft fft(8);
  fft.Compute(d.data());

  EXPECT_NEAR(d[0], 39.0, 1e-5);
  EXPECT_NEAR(d[1], 9.0, 1e-5);
  EXPECT_NEAR(d[2], -28.1924, 1e-3);
  EXPECT_NEAR(d[3], -2.2929, 1e-3);
  EXPECT_NEAR(d[4], 18.0, 1e-3);
  EXPECT_NEAR(d[5], 5.0, 1e-3);
  EXPECT_NEAR(d[6], -9.8076, 1e-3);
  EXPECT_NEAR(d[7], 3.7071, 1e-3);
}

TEST(SimdRfft, RoundTrip) {
  if (!SimdRfft::IsSupported(8)) {
    GTEST_SKIP() << "no NEON in this build";
  }

  for (int32_t n = 8; n <= 2048; n *= 2) {
    std::vector<float> original = RandomSignal(n, 211 + n);

    std::vector<float> d = original;
    SimdRfft forward(n);
    forward.Compute(d.data());

    SimdRfft inverse(n, true);
    inverse.Compute(d.data());

    for (int32_t i = 0; i < n; ++i) {
      EXPECT_NEAR(d[i] / n, original[i], 1e-5) << "n = " << n << " i = " << i;
    }
  }
}

TEST(SimdRfft, MatchesRfft) {
  // Rfft dispatches to SimdRfft when it can, so this mainly checks that the
  // dispatcher keeps the documented layout for the sizes used by the
  // feature extractors.
  for (int32_t n = 8; n <= 2048; n *= 2) {
    std::vector<float> original = RandomSignal(n, 307 + n);

    std::vector<float> actual = original;
    Rfft fft(n);
    fft.Compute(actual.data());

    std::vector<double> re;
    std::vector<double> im;
    NaiveRfft(original, &re, &im);

    ExpectSpectrumNear(actual, re, im, 2e-5);
  }
}

TEST(SimdRfft, InverseOfKnownSpectrum) {
  if (!SimdRfft::IsSupported(512)) {
    GTEST_SKIP() << "no NEON in this build";
  }

  // Forward then inverse of a 512-sample frame: the composition must be n
  // times the input, like kiss_fftri().
  const int32_t n = 512;
  std::vector<float> original = RandomSignal(n, 401);
  std::vector<float> d = original;

  SimdRfft forward(n);
  forward.Compute(d.data());

  SimdRfft inverse(n, true);
  inverse.Compute(d.data());

  double max_diff = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    max_diff = std::max(max_diff,
                        static_cast<double>(std::fabs(d[i] / n - original[i])));
  }
  EXPECT_LT(max_diff, 1e-5);
}

}  // namespace knf
