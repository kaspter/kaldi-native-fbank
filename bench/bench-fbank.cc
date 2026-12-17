// kaldi-native-fbank/bench/bench-fbank.cc
//
// Copyright      2026  Xiaomi Corporation

/**
 * @file bench-fbank.cc
 * @brief Benchmark and feature dump for the fbank pipeline.
 *
 * Two modes:
 *
 * @code
 * bench-fbank              # time the pipeline and each stage
 * bench-fbank dump 100     # print the first 100 frames as CSV
 * @endcode
 *
 * The `dump` mode exists to compare two builds bit-for-bit-ish: run it with
 * `-DKNF_ENABLE_NEON=OFF` and with `-DKNF_ENABLE_NEON=ON` on the same device
 * and diff the two outputs. The input signal is generated from a fixed
 * integer LCG, so both runs see exactly the same samples.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/feature-functions.h"
#include "kaldi-native-fbank/csrc/feature-window.h"
#include "kaldi-native-fbank/csrc/kaldi-math.h"
#include "kaldi-native-fbank/csrc/mel-computations.h"
#include "kaldi-native-fbank/csrc/online-feature.h"
#include "kaldi-native-fbank/csrc/rfft.h"
#include "kaldi-native-fbank/csrc/simd-kernels.h"

namespace {

/// Deterministic test signal: two tones plus integer-LCG noise. Integer
/// arithmetic only, so every platform generates the same samples.
std::vector<float> MakeSignal(int32_t sample_rate, float seconds) {
  const int32_t n = static_cast<int32_t>(sample_rate * seconds);
  std::vector<float> x(n);

  uint32_t seed = 12345;
  for (int32_t i = 0; i < n; ++i) {
    seed = seed * 1103515245u + 12345u;
    // Top 16 bits, mapped to [-1, 1).
    const float noise = (static_cast<float>(seed >> 16) / 32768.0f) - 1.0f;

    const double t = static_cast<double>(i) / sample_rate;
    x[i] = 0.30f * static_cast<float>(std::sin(2 * M_PI * 440.0 * t)) +
           0.20f * static_cast<float>(std::sin(2 * M_PI * 1770.0 * t)) +
           0.05f * noise;
  }
  return x;
}

double MsSince(std::chrono::steady_clock::time_point start) {
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(end - start).count();
}

/// Time `body` over `frames` iterations and return ms per iteration.
template <typename Body>
double TimePerFrame(Body body, int32_t frames) {
  // Warm up: first touch of the buffers and of the frequency tables.
  for (int32_t i = 0; i < 100; ++i) {
    body(i);
  }

  const auto start = std::chrono::steady_clock::now();
  for (int32_t i = 0; i < frames; ++i) {
    body(i);
  }
  return MsSince(start) / frames;
}

int32_t DumpMode(int32_t max_frames) {
  knf::FbankOptions opts;
  opts.frame_opts.samp_freq = 16000;
  opts.frame_opts.dither = 0;  // keep the dump reproducible
  opts.mel_opts.num_bins = 80;

  std::vector<float> wave = MakeSignal(16000, 1.0f);

  knf::OnlineFbank fbank(opts);
  fbank.AcceptWaveform(16000, wave.data(), static_cast<int32_t>(wave.size()));
  fbank.InputFinished();

  const int32_t num_frames = std::min(max_frames, fbank.NumFramesReady());
  for (int32_t f = 0; f < num_frames; ++f) {
    const float *p = fbank.GetFrame(f);
    for (int32_t k = 0; k < opts.mel_opts.num_bins; ++k) {
      printf("%s%.9g", k == 0 ? "" : ",", p[k]);
    }
    printf("\n");
  }
  return 0;
}

}  // namespace

int main(int argc, char *argv[]) {
  if (argc >= 2 && std::strcmp(argv[1], "dump") == 0) {
    const int32_t max_frames = argc >= 3 ? std::atoi(argv[2]) : 100;
    return DumpMode(max_frames);
  }

  const int32_t frames = 20000;

  // Optional argument: number of mel bins. Narrow filters (80 bins on a
  // 512-point FFT) fall back to the scalar kernel on purpose, wide ones (25
  // bins) use the vector kernel.
  knf::FbankOptions opts;
  opts.frame_opts.samp_freq = 16000;
  opts.frame_opts.dither = 0;  // dither is a RNG, it cannot be vectorized
  opts.mel_opts.num_bins = argc >= 2 ? std::atoi(argv[1]) : 80;

  std::vector<float> wave = MakeSignal(16000, 10.0f);

  // 1. Whole pipeline, through the public online interface.
  knf::OnlineFbank fbank(opts);
  const auto start = std::chrono::steady_clock::now();
  fbank.AcceptWaveform(16000, wave.data(), static_cast<int32_t>(wave.size()));
  fbank.InputFinished();
  const double total_ms = MsSince(start);
  const int32_t num_frames = fbank.NumFramesReady();

  double sink = 0.0;
  for (int32_t f = 0; f < num_frames; ++f) {
    sink += fbank.GetFrame(f)[7];
  }

  // 2. Stages, driven by hand with the same options.
  const int32_t frame_length = opts.frame_opts.WindowSize();
  const int32_t padded = opts.frame_opts.PaddedWindowSize();
  knf::FeatureWindowFunction window_function(opts.frame_opts);

  // Every stage is timed on its own copy of its input, so that repeated
  // iterations do not compound (an FFT of an FFT overflows in a few steps).
  std::vector<float> frame(padded);
  std::vector<float> work(padded);

  const int32_t max_offset = static_cast<int32_t>(wave.size()) - frame_length;
  const double window_ms = TimePerFrame(
      [&](int32_t i) {
        const int32_t offset = (i * 160) % max_offset;
        std::copy(wave.begin() + offset, wave.begin() + offset + frame_length,
                  work.begin());
        float energy = 0.0f;
        knf::ProcessWindow(opts.frame_opts, window_function, work.data(),
                           &energy);
        sink += work[i % frame_length];
      },
      frames);

  // Take one processed frame as the input of the remaining stages.
  {
    const int32_t offset = 160;
    std::copy(wave.begin() + offset, wave.begin() + offset + frame_length,
              frame.begin());
    float energy = 0.0f;
    knf::ProcessWindow(opts.frame_opts, window_function, frame.data(), &energy);
  }

  knf::Rfft fft(padded);
  const double rfft_ms = TimePerFrame(
      [&](int32_t i) {
        std::copy(frame.begin(), frame.end(), work.begin());
        fft.Compute(work.data());
        sink += work[i % padded];
      },
      frames);

  std::vector<float> spectrum(padded);
  knf::Rfft(padded).Compute(frame.data());  // frame -> packed spectrum
  knf::ComputePowerSpectrum(&frame);

  const double power_ms = TimePerFrame(
      [&](int32_t i) {
        std::copy(frame.begin(), frame.end(), spectrum.begin());
        knf::ComputePowerSpectrum(&spectrum);
        sink += spectrum[i % (padded / 2 + 1)];
      },
      frames);

  const double sqrt_ms = TimePerFrame(
      [&](int32_t i) {
        std::copy(spectrum.begin(), spectrum.end(), work.begin());
        knf::Sqrt(work.data(), padded / 2 + 1);
        sink += work[i % (padded / 2 + 1)];
      },
      frames);

  // MelBanks::Compute() leaves the power spectrum untouched, so this loop
  // needs no per-iteration copy.
  knf::MelBanks mel_banks(opts.mel_opts, opts.frame_opts, 1.0f);
  std::vector<float> mel(opts.mel_opts.num_bins);
  const double mel_ms = TimePerFrame(
      [&](int32_t i) {
        mel_banks.Compute(spectrum.data(), mel.data());
        sink += mel[i % mel.size()];
      },
      frames);

  // The log of the mel energies: the last per-frame loop that is still
  // scalar, kept in the table so the next round of work is visible.
  std::vector<float> log_mel(opts.mel_opts.num_bins);
  const float eps = opts.eps;
  const double log_ms = TimePerFrame(
      [&](int32_t i) {
        for (int32_t k = 0; k != opts.mel_opts.num_bins; ++k) {
          log_mel[k] = std::log(std::max(mel[k], eps));
        }
        sink += log_mel[i % log_mel.size()];
      },
      frames);

  const double sum_ms =
      window_ms + rfft_ms + power_ms + sqrt_ms + mel_ms + log_ms;

  printf("kaldi-native-fbank benchmark\n");
  printf("  simd backend : %s\n", knf::SimdUsesNeon() ? "neon" : "scalar");
  printf("  frames       : %d x %d ms shift\n", num_frames,
         static_cast<int32_t>(opts.frame_opts.frame_shift_ms));
  printf("  fft points   : %d (padded)\n", opts.frame_opts.PaddedWindowSize());
  printf("  mel bins     : %d\n", opts.mel_opts.num_bins);
  printf("  checksum     : %.6f (keeps the compiler honest)\n", sink);
  printf("\n");
  printf("  %-22s %12s %8s\n", "stage", "ms/frame", "share");
  printf("  %-22s %12.6f %7.1f%%\n", "extract+window", window_ms,
         100.0 * window_ms / sum_ms);
  printf("  %-22s %12.6f %7.1f%%\n", "rfft", rfft_ms, 100.0 * rfft_ms / sum_ms);
  printf("  %-22s %12.6f %7.1f%%\n", "power spectrum", power_ms,
         100.0 * power_ms / sum_ms);
  printf("  %-22s %12.6f %7.1f%%\n", "sqrt", sqrt_ms, 100.0 * sqrt_ms / sum_ms);
  printf("  %-22s %12.6f %7.1f%%\n", "mel", mel_ms, 100.0 * mel_ms / sum_ms);
  printf("  %-22s %12.6f %7.1f%%\n", "log(mel)", log_ms,
         100.0 * log_ms / sum_ms);
  printf("  %-22s %12.6f %7.1f%%\n", "sum of stages", sum_ms, 100.0);
  printf("\n");
  printf("  %-22s %12.6f\n", "pipeline (ms/frame)", total_ms / num_frames);
  printf("  %-22s %12.1f\n", "pipeline (frames/s)",
         num_frames / (total_ms / 1000.0));
  printf("  %-22s %12.2f\n", "pipeline (x realtime)",
         (num_frames / (total_ms / 1000.0)) /
             (1000.0 / opts.frame_opts.frame_shift_ms));

  return 0;
}
