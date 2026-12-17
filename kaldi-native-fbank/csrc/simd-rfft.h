// kaldi-native-fbank/csrc/simd-rfft.h
//
// Copyright      2026  Kaspter Ju

/**
 * @file simd-rfft.h
 * @brief NEON implementation of the n-point real DFT used by Rfft.
 *
 * The transform is a Stockham auto-sort radix-2 FFT over the n/2 point
 * complex sequence @f$ z_j = x_{2j} + i\,x_{2j+1} @f$, followed by the usual
 * "two real signals packed in one complex FFT" untangling step. It produces
 * the same layout as Rfft:
 *
 * @code
 * out[0]       = R[0]
 * out[1]       = R[n/2]
 * out[2 * k]   = R[k], 1 <= k < n/2
 * out[2 * k+1] = I[k], 1 <= k < n/2
 * @endcode
 *
 * Stockham keeps the output in natural order (no bit-reversal pass) and every
 * inner loop runs over a contiguous run of at least four elements, which is
 * what makes it worth vectorizing.
 *
 * Only power-of-two sizes are supported. Rfft falls back to kissfft for every
 * other size, and for every non-NEON build.
 *
 * @par Used by:
 * Rfft::RfftImpl, i.e. FbankComputer, MfccComputer, WhisperFeatureComputer,
 * Stft and IStft.
 *
 * @see Rfft
 */

#ifndef KALDI_NATIVE_FBANK_CSRC_SIMD_RFFT_H_
#define KALDI_NATIVE_FBANK_CSRC_SIMD_RFFT_H_

#include <cstdint>
#include <vector>

#include "kaldi-native-fbank/csrc/simd-kernels.h"

namespace knf {

/// @brief Real DFT of a power-of-two size, computed with NEON.
///
/// The object owns its twiddle tables and its scratch buffers, so it is not
/// reentrant: use one object per thread, exactly like Rfft.
///
/// @par Accuracy
/// The twiddle factors are evaluated in double precision and rounded to
/// float; the butterflies run in float. The result differs from kissfft by
/// float rounding noise (a few 1e-6 relative), never by construction.
///
/// @par Used by:
/// Rfft::RfftImpl.
///
/// @see Rfft
class SimdRfft {
 public:
  /// @brief Return true if SimdRfft can handle an n-point transform.
  ///
  /// @param [in] n  Number of real input samples.
  ///
  /// @return true when this build has NEON, `n` is a power of two and
  ///         @f$ n \ge 8 @f$.
  static bool IsSupported(int32_t n);

  /// @brief Construct the transform and precompute its twiddle tables.
  ///
  /// @param [in] n        Number of real samples; must be a power of two and
  ///                      at least 8.
  /// @param [in] inverse  true to compute the inverse transform.
  ///
  /// @throw std::invalid_argument if `n` is not supported, see
  ///        IsSupported().
  explicit SimdRfft(int32_t n, bool inverse = false);

  /// @brief Transform in place, in the layout described in the file comment.
  ///
  /// @param [in,out] in_out  Array of `n` floats. For the forward transform
  ///                         it holds the signal on input and the packed half
  ///                         spectrum on output; for the inverse transform
  ///                         the other way round.
  ///
  /// @note Neither the forward nor the inverse transform is normalized: the
  ///       inverse transform of a forward transform yields `n` times the
  ///       original signal, like kiss_fftri().
  void Compute(float *in_out);

  /// @brief Return the transform size, i.e. the number of real samples.
  int32_t Size() const { return n_; }

  /// @brief Return true if this object computes the inverse transform.
  bool IsInverse() const { return inverse_; }

 private:
  /// Complex FFT of size m_ over the split arrays (re, im), in place.
  void ComplexFft(float *re, float *im);

  /// First Stockham stage, where the output of one butterfly pair is written
  /// to two adjacent elements.
  void StageFirst(float *xr, float *xi, float *yr, float *yi, int32_t l,
                  const float *wr, const float *wi) const;

  /// Every later Stockham stage: `mm` butterflies share one twiddle.
  void StageGeneral(float *xr, float *xi, float *yr, float *yi, int32_t l,
                    int32_t mm, const float *wr, const float *wi) const;

  /// Two radix-2 stages fused into one radix-4 pass.
  void Stage4(float *xr, float *xi, float *yr, float *yi, int32_t l, int32_t mm,
              const float *wr, const float *wi) const;

  /// Turn the m-point complex spectrum into the packed real spectrum.
  void SplitForward(const float *re, const float *im, float *out) const;

  /// Rebuild the m-point complex spectrum from the packed real spectrum.
  void SplitInverse(const float *in, float *re, float *im) const;

  int32_t n_ = 0;         ///< Number of real samples.
  int32_t m_ = 0;         ///< n_ / 2, i.e. the complex FFT size.
  bool inverse_ = false;  ///< Which direction the tables were built for.

  /// Twiddle tables of the complex FFT stages, concatenated; stage `s` owns
  /// `tw_offset_[s] .. tw_offset_[s + 1] - 1`.
  std::vector<float> tw_re_;
  std::vector<float> tw_im_;
  std::vector<int32_t> tw_offset_;

  /// @f$ W_n^k @f$ for k in [0, m_], used by the untangling step.
  std::vector<float> sp_re_;
  std::vector<float> sp_im_;

  /// Ping-pong buffers of the complex FFT, and the scratch used by Compute()
  /// to deinterleave the input / interleave the output.
  std::vector<float> buf_re_;
  std::vector<float> buf_im_;
  std::vector<float> tmp_re_;
  std::vector<float> tmp_im_;
};

}  // namespace knf

#endif  // KALDI_NATIVE_FBANK_CSRC_SIMD_RFFT_H_
