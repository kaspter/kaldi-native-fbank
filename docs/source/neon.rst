ARM NEON acceleration
=====================

The feature extractors are memory-light and frame-synchronous: a 25 ms frame
of 16 kHz audio is 400 samples, zero-padded to 512 points, and turned into
80 log-mel bins. Almost all of the work is a handful of short float loops
that run once per 10 ms. On a Cortex-A the compiler does not vectorize them
(they reduce, they alias, or they are too short for the auto-vectorizer to
bother), so they are written against NEON explicitly.

What is vectorized
------------------

Two files hold the whole SIMD layer:

``kaldi-native-fbank/csrc/simd-kernels.h``
   Element-wise and reduction kernels on plain float arrays:
   ``VecInnerProduct`` (frame energy), ``VecRemoveDcOffset``,
   ``VecPreemphasize``, ``VecMulAssign`` (window), ``VecPowerSpectrum``,
   ``VecSqrt`` and ``VecMelEnergy`` (one triangular mel filter).

``kaldi-native-fbank/csrc/simd-rfft.h``
   ``SimdRfft``, a real DFT of power-of-two size: a Stockham auto-sort
   radix-2 FFT over the packed ``n/2``-point complex sequence, plus the
   standard untangling step. It replaces kissfft for the sizes the feature
   extractors use (512 points for a 25 ms frame at 16 kHz) and leaves every
   other size on kissfft.

These are the only places where the pipeline spends measurable time:

============================  ==========================================
stage                         kernel
============================  ==========================================
frame extraction + windowing  ``VecMulAssign``, ``VecRemoveDcOffset``,
                              ``VecPreemphasize``, ``VecInnerProduct``
real FFT                      ``SimdRfft``
power spectrum                ``VecPowerSpectrum``
magnitude (``--use-power=0``) ``VecSqrt``
mel filterbank                ``VecMelEnergy``
============================  ==========================================

The scalar implementation of every kernel is kept, and is byte-for-byte the
code it replaces, so a non-NEON build behaves exactly like upstream. The
selection is a compile-time switch:

.. code-block:: cmake

   cmake .. -DKNF_ENABLE_NEON=ON     # default; NEON is used when the target has it
   cmake .. -DKNF_ENABLE_NEON=OFF    # scalar reference build

NEON is detected through ``__ARM_NEON`` (armv7 with ``-mfpu=neon``) or
``__aarch64__`` (always on). ``tests/../toolchains/arm-linux-gnueabihf.toolchain.cmake``
already enables the NEON unit for armv7; a hand-rolled armv7 build must pass
``-mfpu=neon -mfloat-abi=hard``. Builds without the switch compile the scalar
kernels and never include ``<arm_neon.h>``.

Accuracy
--------

The kernels never change a formula, only the order of the accumulation:

* ``VecMulAssign``, ``VecPreemphasize`` and ``VecPowerSpectrum`` are
  bit-exact: they are element-wise, no reduction happens.
* ``VecSqrt`` uses the IEEE-754 correctly rounded square root (``vsqrtq_f32``
  on aarch64; armv7 keeps the scalar loop because 32-bit NEON has no vector
  square root), so it is bit-exact as well.
* ``VecInnerProduct``, ``VecRemoveDcOffset`` and ``VecMelEnergy`` sum with
  four lanes instead of one, which changes the result by float rounding
  noise, below 1e-6 relative for a 400-sample frame.
* ``SimdRfft`` differs from kissfft by a few 1e-6 relative, the amount any
  two float FFT implementations differ by.

``bench-fbank dump N`` prints the first ``N`` frames of a deterministic
signal, so the two builds can be compared directly::

   ./build-scalar/bin/bench-fbank dump 900 > scalar.csv
   ./build-neon/bin/bench-fbank dump 900 > neon.csv
   python3 -c "import numpy as np; a=np.loadtxt('scalar.csv',delimiter=','); \
   b=np.loadtxt('neon.csv',delimiter=','); print(abs(a-b).max())"

The difference observed between a scalar x86-64 build and a NEON aarch64
build is the same order as the difference between two scalar builds on those
two platforms, i.e. the vector code adds no error of its own.

Benchmarking
------------

``bench/bench-fbank.cc`` reports the cost of the whole pipeline and of each
stage, and tells which backend it measured::

   cmake -B build -DKALDI_NATIVE_FBANK_BUILD_BENCH=ON
   cmake --build build
   ./build/bin/bench-fbank        # 80 mel bins, the usual ASR setup
   ./build/bin/bench-fbank 25     # wide filters: the vector mel kernel pays off

Build the same commit twice, with ``-DKNF_ENABLE_NEON=ON`` and
``-DKNF_ENABLE_NEON=OFF``, and run both binaries on the target device. Do not
compare across machines, and do not compare under an emulator: qemu (or any
other TCG) spends most of its time translating, which hides the effect
completely.
