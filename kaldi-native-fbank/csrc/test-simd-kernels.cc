// kaldi-native-fbank/csrc/test-simd-kernels.cc
//
// Copyright      2026  Xiaomi Corporation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/simd-kernels.h"

namespace knf {

namespace {

std::vector<float> RandomVector(int32_t n, uint32_t seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (int32_t i = 0; i < n; ++i) {
    v[i] = dist(gen);
  }
  return v;
}

/// Lengths that exercise the vector body, the 8-wide block, the 4-wide block
/// and every possible tail.
const int32_t kLengths[] = {0,  1,  2,  3,  4,  5,  7,   8,   9,
                            15, 16, 17, 31, 32, 63, 100, 400, 512};

double Dot(const std::vector<float> &a, const std::vector<float> &b) {
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += static_cast<double>(a[i]) * b[i];
  }
  return sum;
}

}  // namespace

TEST(SimdKernels, ReportBackend) {
  // Not a check of the numbers, just of the compile-time switch: it must not
  // change between the header and the library.
  std::cout << "simd backend: " << (SimdUsesNeon() ? "neon" : "scalar") << "\n";
}

TEST(SimdKernels, InnerProduct) {
  for (int32_t n : kLengths) {
    std::vector<float> a = RandomVector(n, 17 + n);
    std::vector<float> b = RandomVector(n, 91 + n);

    double expected = Dot(a, b);
    float actual = VecInnerProduct(a.data(), b.data(), n);

    EXPECT_NEAR(actual, expected, 1e-4 * std::fabs(expected) + 1e-6)
        << "n = " << n;
  }
}

TEST(SimdKernels, InnerProductOfSelfIsEnergy) {
  for (int32_t n : kLengths) {
    std::vector<float> a = RandomVector(n, 5 + n);
    double expected = Dot(a, a);
    float actual = VecInnerProduct(a.data(), a.data(), n);
    EXPECT_NEAR(actual, expected, 1e-4 * std::fabs(expected) + 1e-6)
        << "n = " << n;
  }
}

TEST(SimdKernels, RemoveDcOffset) {
  for (int32_t n : kLengths) {
    if (n <= 0) {
      continue;
    }
    std::vector<float> expected = RandomVector(n, 23 + n);
    std::vector<float> actual = expected;

    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
      sum += expected[i];
    }
    double mean = sum / n;
    for (int32_t i = 0; i < n; ++i) {
      expected[i] = static_cast<float>(expected[i] - mean);
    }

    VecRemoveDcOffset(actual.data(), n);

    for (int32_t i = 0; i < n; ++i) {
      EXPECT_NEAR(actual[i], expected[i], 1e-5) << "n = " << n << " i = " << i;
    }
  }
}

TEST(SimdKernels, Preemphasize) {
  const float coeff = 0.97f;
  for (int32_t n : kLengths) {
    if (n <= 0) {
      continue;
    }
    std::vector<float> expected = RandomVector(n, 41 + n);
    std::vector<float> actual = expected;

    for (int32_t i = n - 1; i > 0; --i) {
      expected[i] = expected[i] - coeff * expected[i - 1];
    }
    expected[0] = expected[0] - coeff * expected[0];

    VecPreemphasize(actual.data(), n, coeff);

    for (int32_t i = 0; i < n; ++i) {
      EXPECT_NEAR(actual[i], expected[i], 1e-6) << "n = " << n << " i = " << i;
    }
  }
}

TEST(SimdKernels, PreemphasizeOfZeroCoeffIsIdentity) {
  std::vector<float> input = RandomVector(400, 7);
  std::vector<float> actual = input;
  // Zero would be a no-op in ProcessWindow(); the kernel itself subtracts
  // nothing but keeps the d[0] handling consistent.
  VecPreemphasize(actual.data(), actual.size(), 0.0f);
  for (size_t i = 0; i < input.size(); ++i) {
    EXPECT_FLOAT_EQ(actual[i], input[i]);
  }
}

TEST(SimdKernels, MulAssign) {
  for (int32_t n : kLengths) {
    std::vector<float> d = RandomVector(n, 61 + n);
    std::vector<float> w = RandomVector(n, 67 + n);
    std::vector<float> expected(n);
    for (int32_t i = 0; i < n; ++i) {
      expected[i] = d[i] * w[i];
    }

    VecMulAssign(d.data(), w.data(), n);

    for (int32_t i = 0; i < n; ++i) {
      EXPECT_FLOAT_EQ(d[i], expected[i]) << "n = " << n << " i = " << i;
    }
  }
}

TEST(SimdKernels, PowerSpectrum) {
  for (int32_t half_dim : kLengths) {
    if (half_dim < 1) {
      continue;
    }
    const int32_t dim = 2 * half_dim;
    std::vector<float> expected = RandomVector(dim, 73 + half_dim);
    std::vector<float> actual = expected;

    // Reference: bins 1 .. half_dim - 1, plus the two special cases.
    std::vector<float> ref(dim);
    ref[0] = expected[0] * expected[0];
    ref[half_dim] = expected[1] * expected[1];
    for (int32_t i = 1; i < half_dim; ++i) {
      float re = expected[2 * i];
      float im = expected[2 * i + 1];
      ref[i] = re * re + im * im;
    }

    VecPowerSpectrum(actual.data(), half_dim);

    for (int32_t i = 0; i <= half_dim; ++i) {
      EXPECT_FLOAT_EQ(actual[i], ref[i])
          << "half_dim = " << half_dim << " i = " << i;
    }
  }
}

TEST(SimdKernels, Sqrt) {
  for (int32_t n : kLengths) {
    std::vector<float> d = RandomVector(n, 79 + n);
    std::vector<float> expected(n);
    for (int32_t i = 0; i < n; ++i) {
      expected[i] = std::sqrt(std::fabs(d[i]));
      d[i] = std::fabs(d[i]);
    }

    VecSqrt(d.data(), n);

    for (int32_t i = 0; i < n; ++i) {
      EXPECT_FLOAT_EQ(d[i], expected[i]) << "n = " << n << " i = " << i;
    }
  }
}

TEST(SimdKernels, MelEnergy) {
  for (int32_t n : kLengths) {
    std::vector<float> power = RandomVector(n, 83 + n);
    // Mel weights are non-negative and narrower than the spectrum.
    std::vector<float> weights(n);
    for (int32_t i = 0; i < n; ++i) {
      weights[i] = std::fabs(power[i]);
    }

    double expected = Dot(weights, power);
    float actual = VecMelEnergy(power.data(), weights.data(), n);

    EXPECT_NEAR(actual, expected, 1e-4 * std::fabs(expected) + 1e-6)
        << "n = " << n;
  }
}

TEST(SimdKernels, MelEnergyAccumulatesAllElements) {
  // A weight vector with a single non-zero element, at every position: any
  // element skipped by the vector body or the tail changes the result.
  const int32_t n = 37;
  std::vector<float> power(n, 1.0f);
  std::vector<float> weights(n, 0.0f);
  for (int32_t i = 0; i < n; ++i) {
    std::fill(weights.begin(), weights.end(), 0.0f);
    weights[i] = 2.0f;
    EXPECT_FLOAT_EQ(VecMelEnergy(power.data(), weights.data(), n), 2.0f)
        << "i = " << i;
  }
}

}  // namespace knf
