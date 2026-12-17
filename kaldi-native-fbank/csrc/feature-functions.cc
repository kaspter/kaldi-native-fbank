/**
 * Copyright 2009-2011  Karel Vesely;  Petr Motlicek;  Microsoft Corporation
 *                2013  Johns Hopkins University (author: Daniel Povey)
 *                2014  IMSL, PKU-HKUST (author: Wei Shi)
 * Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
 *
 * This file is copied/modified from kaldi/src/feat/feature-functions.cc
 *
 * See LICENSE for clarification regarding multiple authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kaldi-native-fbank/csrc/feature-functions.h"

#include <cstdint>
#include <vector>

#include "kaldi-native-fbank/csrc/simd-kernels.h"

namespace knf {

void ComputePowerSpectrum(std::vector<float> *complex_fft) {
  // in_out holds [real0, realN/2, real1, im1, real2, im2, ...]; dim / 2 is
  // the index of the Nyquist bin.
  int32_t dim = complex_fft->size();
  VecPowerSpectrum(complex_fft->data(), dim / 2);
}

}  // namespace knf
