// kaldi-native-fbank/csrc/simd-kernels.h
//
// Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
// Copyright      2026  Kaspter Ju
//
// The scalar branches are taken from feature-window.cc,
// feature-functions.cc, mel-computations.cc and kaldi-math.cc of this
// project and keep their original form.

/**
 * @file simd-kernels.h
 * @brief Float kernels shared by feature extraction, with an optional ARM
 *        NEON implementation.
 *
 * Every kernel declared here has two implementations, selected at compile
 * time:
 *
 *  - a scalar implementation, used everywhere else. It is written exactly
 *    like the code it replaces, so a non-NEON build stays bit-identical to
 *    upstream kaldi-native-fbank;
 *  - a NEON implementation, used when the target defines `KNF_USE_NEON`.
 *
 * `KNF_USE_NEON` defaults to 1 for an ARM target that enables the NEON unit
 * (`-mfpu=neon` on armv7, always on on aarch64) and to 0 otherwise. Define
 * it to 0 to force the scalar path, e.g. to A/B benchmark the two builds on
 * the same device:
 *
 * @code
 * cmake .. -DKNF_ENABLE_NEON=OFF
 * @endcode
 *
 * A 32-bit NEON unit has no vector square root, so armv7 runs the square root
 * scalar. Define `KNF_NEON_HAVE_VSQRT` to take the vector form anyway, which
 * is what the x86 NEON translation shim used for benchmarking wants; aarch64
 * always has it.
 *
 * @par Accuracy
 * The NEON kernels change the summation order of the reductions (four
 * independent accumulators instead of one), so their results differ from the
 * scalar ones by float rounding noise, typically less than 1e-6 relative.
 * They never change the formula being evaluated. Operations that are exactly
 * rounded by IEEE-754, such as the element-wise multiply, the pre-emphasis
 * difference and the square root, are bit-exact.
 *
 * @par Used by:
 * FeatureWindowFunction::Apply(), ProcessWindow(), InnerProduct(),
 * ExtractWindow(), ComputePowerSpectrum(), Sqrt() and MelBanks::Compute().
 */

#ifndef KALDI_NATIVE_FBANK_CSRC_SIMD_KERNELS_H_
#define KALDI_NATIVE_FBANK_CSRC_SIMD_KERNELS_H_

#include <cstdint>

#if !defined(KNF_USE_NEON)
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64)
#define KNF_USE_NEON 1
#else
#define KNF_USE_NEON 0
#endif
#endif

#if KNF_USE_NEON
#include <arm_neon.h>
#endif

namespace knf {

/// @brief Return true if this translation unit was built with the NEON
///        kernels.
///
/// Useful in tests and benchmarks to report which path is measured, and in
/// log lines printed by applications that care about the code path taken.
///
/// @return true if `KNF_USE_NEON` is 1, false otherwise.
inline bool SimdUsesNeon() { return KNF_USE_NEON != 0; }

/** @brief Return the dot product of two equal-length vectors.
 *
 * Computes
 * @f[ \sum_{i=0}^{n-1} a_i b_i @f]
 *
 * @param [in] a  Pointer to the first vector, of size `n`.
 * @param [in] b  Pointer to the second vector, of size `n`.
 * @param [in] n  Number of elements; may be zero.
 *
 * @return The dot product. When `a == b` this is the squared L2 norm, which
 *         is how ProcessWindow() computes the frame energy.
 *
 * @par Used by:
 * InnerProduct(), which is used by ProcessWindow() and
 * FbankComputer::Compute() / MfccComputer::Compute().
 */
float VecInnerProduct(const float *a, const float *b, int32_t n);

/** @brief Subtract the mean of the frame from every sample, in place.
 *
 * Computes @f$ \mu = \frac{1}{n}\sum_i d_i @f$ and then @f$ d_i \leftarrow
 * d_i - \mu @f$ for every @f$ i @f$.
 *
 * @param [in,out] d  The frame, modified in place.
 * @param [in] n      Number of samples; must be positive.
 *
 * @par Used by:
 * ProcessWindow(), when `FrameExtractionOptions::remove_dc_offset` is true
 * (the default).
 */
void VecRemoveDcOffset(float *d, int32_t n);

/** @brief Apply the first-order pre-emphasis filter, in place.
 *
 * Computes
 * @f[ d_i \leftarrow d_i - c\,d_{i-1}, \qquad i = n-1 \ldots 1, \qquad
 *     d_0 \leftarrow d_0 - c\,d_0 @f]
 *
 * The samples are visited from the last one to the first, so that
 * @f$ d_{i-1} @f$ is still the unfiltered input when it is read. The NEON
 * implementation keeps that order for the same reason.
 *
 * @param [in,out] d      The frame, modified in place.
 * @param [in] n          Number of samples; must be positive.
 * @param [in] coeff      The pre-emphasis coefficient, in [0, 1].
 *
 * @par Used by:
 * ProcessWindow(), when `FrameExtractionOptions::preemph_coeff` is non-zero.
 */
void VecPreemphasize(float *d, int32_t n, float coeff);

/** @brief Multiply two vectors element-wise, storing into the first one.
 *
 * Computes @f$ d_i \leftarrow d_i \, w_i @f$ for every @f$ i @f$.
 *
 * @param [in,out] d  The vector to scale, modified in place.
 * @param [in] w      The scale factors.
 * @param [in] n      Number of elements; may be zero.
 *
 * @par Used by:
 * FeatureWindowFunction::Apply().
 */
void VecMulAssign(float *d, const float *w, int32_t n);

/** @brief Convert a packed half spectrum into a power spectrum, in place.
 *
 * On input `p` holds the layout produced by Rfft, i.e.
 * `[re[0], re[n/2], re[1], im[1], re[2], im[2], ...]` with
 * `half_dim == n / 2`. On output it holds
 * @f[ p_k = \mathrm{re}[k]^2 + \mathrm{im}[k]^2, \qquad 0 \le k \le
 *     \mathrm{half\_dim} @f]
 * with @f$ \mathrm{im}[0] = \mathrm{im}[n/2] = 0 @f$.
 *
 * The transform is done in place, which is safe because bin @f$ k @f$ is
 * always read from index @f$ 2k > k @f$ (for @f$ k \ge 1 @f$): an ascending
 * sweep never overwrites a bin it has not consumed yet.
 *
 * @param [in,out] p         The packed spectrum of size `2 * half_dim`.
 * @param [in] half_dim      Number of complex bins minus one, i.e. `n / 2`.
 *
 * @par Used by:
 * ComputePowerSpectrum().
 */
void VecPowerSpectrum(float *p, int32_t half_dim);

/** @brief Replace every element by its square root, in place.
 *
 * @param [in,out] p  The vector, modified in place.
 * @param [in] n      Number of elements; may be zero.
 *
 * @par Used by:
 * Sqrt(), which is used by FbankComputer when `use_power` is false.
 */
void VecSqrt(float *p, int32_t n);

/** @brief Return the energy of one triangular mel filter.
 *
 * Computes
 * @f[ \sum_{k=0}^{n-1} w_k \, P_{k + \mathrm{offset}} @f]
 * where `w` points to the filter weights and `power` to
 * @f$ P_{\mathrm{offset}} @f$.
 *
 * @param [in] power    Pointer to the power spectrum at the filter offset.
 * @param [in] weights  The filter weights, of size `n`.
 * @param [in] n        Number of non-zero weights of this filter.
 *
 * @return The mel energy of this bin, before any flooring.
 *
 * @par Used by:
 * MelBanks::Compute().
 */
float VecMelEnergy(const float *power, const float *weights, int32_t n);

}  // namespace knf

#endif  // KALDI_NATIVE_FBANK_CSRC_SIMD_KERNELS_H_
