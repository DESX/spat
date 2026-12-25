# Design

## Layout

```
core/       dsp::core      views, status codes, deadlines, backends, aligned memory, SIMD, FFT
caf/        dsp::caf       time-frequency synchronisation
despread/   dsp::despread  despreading and tracking
turbo/      dsp::turbo     iterative decoding
```

Each directory holds `include/dsp/<name>.hpp` (the whole public interface), `src/`, `tests/`
and `bench/`. Components depend on `core` and never on each other.

The repository root is the library, rather than a subdirectory per library: the components
need the same views, deadlines and CPU detection, and a consumer gets one `add_subdirectory`
with switches instead of several projects that must agree on a shared one.

## Rules all components follow

- **Plan, workspace, call.** `prepare` validates everything, computes every table and returns an
  immutable plan, or a status and a message. A workspace is the scratch memory of one caller.
  The processing call is `const`, does not allocate (tested by counting `operator new`) and gives
  the same output for the same input, whatever the thread count.
- **Zero copy.** Input is a `ring_view`: two contiguous parts, the second empty if the data does
  not wrap. Kernels get pointers into the caller's memory. `fetch` gathers into scratch only the
  one stretch that straddles the wrap.
- **Errors are values.** `status` says whether the call could do its job; the outcome of the job
  (no detection, CRC failed) is a separate field. Non-finite input is reported, never decoded.
- **Deadlines** are polled between units of work: groups of delays, symbols, half iterations.
  A call returns what it had so far.
- **Backends** are chosen per plan at run time: `reference`, `simd128` (NEON or SSE2), `avx2`.

What agrees with the reference backend, as tested:

| | exact | tolerance |
|---|---|---|
| `int16` correlation sums | yes | |
| search | detection decision on clear signals | estimates within their reported uncertainty |
| despreading | status, sample adjustments; bits whose soft value is not within 1e-3 of zero | soft values within 2e-4 of the amplitude (or of their rms, if larger), for symbols up to about 10^6 samples: float partial sums drift to 1.2e-3 at 4 * 10^6 |
| turbo | status; for blocks both decode, the bits | iteration count within two half iterations; one max-log pass 1e-3; one log-MAP pass 0.02 (LLR units, unit-size inputs); final LLRs 5 % |

A block that does not decode is an exception: the iteration is then chaotic, and float and double
wander apart. Both report failure, but the candidate bits may differ. A decision that rests on a
near tie can also part them at any SNR: a CRC that passes one half iteration earlier, a stopping
measure that lands on its target. Over 200000 randomised decodes 2.3 % differed from the
reference backend in some detail, and 0.02 % were decoded by one backend and not the other.
Likewise, right at the detection threshold the search methods disagree on a few percent of
captures.

## Synchronisation

**Surface.** For each delay, the product of samples and conjugate reference is summed over short
blocks, and a small FFT over the block sums gives all frequencies at once. The block is the
longest power of two that loses at most 0.5 dB at the edge of the frequency window. Block sums
come from one of

- `direct_*`: multiply-accumulate, one delay at a time. Cheapest for a few delays.
- `spectral`: FFT correlation partitioned into the same blocks, many delays at once.

`automatic` compares operation counts. The bench's crossover table (no signal, windows of
20 to 3200 delays) has it pick the faster method at every size on AMD EPYC 9V74 and Neoverse
N2; the switch to `spectral` falls between 50 and 100 delays on both. On an efficiency core
of a hybrid Intel part `spectral` was already 25 % faster at 20 delays: the crossover moves
with the core, and a caller pinned to one kind can set `how`.

It works outwards from the centre of the window, both
sides in step, and by default stops at the first detection. That order is a policy:
`peak_policy::strongest` visits everything, and can fill a caller's array with the full surface.
Refinement is bounded: after 64 candidates a side, only those whose coarse value could beat
the best peak so far, or exceeds every one refined yet, are refined (`flag_capped`). A strong
sweep across a wide frequency window had sent thousands of its own sidelobes to refinement,
5 to 8 s for one search.

The reference's mean frequency and bandwidth are taken over one cycle of frequency that
starts in the emptiest part of its spectrum if the edge at half the sample rate is not empty;
otherwise a reference tuned near that edge is split between both ends, and its interpolator
and sigmas come out wrong (24 sigmas of delay error at 0.5 cycles per sample, now 0.9).

**Decision.** A coarse cell can read low because the peak lies between grid points. So the grid
only nominates: the gate is lowered by the known worst-case loss, and the accept decision is made
on the exact correlation at the refined peak. Noise is the median level of the rows visited,
with the row peak left out and the signal's own sidelobes subtracted. The subtraction may not
go below the noise the samples themselves show once the fitted signal (the reference at the
nearest whole delay and its slope, for the fraction) is taken out, weighed as a correlation
cell sees it: the sum over lags of their autocorrelation times the reference's, out to 3
resolution cells. The power left over (lag 0 alone) would do only for white noise. Noise
confined to the reference's band, as after a receive filter, reads lower there by about the
samples per symbol, and using it made the SNR 4 to 12 dB high and false alarms at 13 dB 45
times as frequent; the review that found this measured 4.3e-2 per search, against 1.3e-4 now.
The coarse rows themselves read low in such noise (block sums lose the correlation across
block edges: 0.94 of the true level at 2 samples per symbol, 0.68 at 12), so within 6 dB of
the threshold the band estimate overrules them when it is 30 % higher. On the review's cases
(2 to 12 samples per symbol, 25 dB) the SNR is now within 0.03 dB on average, 0.4 to 0.55 dB
RMS. Far above the threshold the rows keep some of the signal's own sidelobes, so the SNR
reads low: 1.3 dB on average over the randomised test, which draws a third of its trials in
band-limited noise. Elevated ridges along
either axis (impulses, tones) are rejected. A peak outside the window is reported as `widen`;
so is a detection inside it that lies within the guard distance and 4 frequency cells of a
peak at least 6 dB stronger just outside, since it is most likely that peak's sidelobe. A
candidate near a point already refined is skipped, unless its coarse value is higher than
what that refinement found (then refinement stopped on a shoulder).

**Estimates** come with one-sigma uncertainties from the Cramér-Rao bound, including the coupling
between delay and frequency; measured scatter is 0.97 to 1.15 of the reported value.

**Refinement accuracy.** At high SNR the peak is so flat that the surface model must be right to
about 1e-4 in power, or the maximum moves by more than its own uncertainty. Three things are
needed for that, all found with the randomised test (see Testing):

- The lag interpolator is a Kaiser-windowed sinc of 17 taps with beta 7: its gain is flat to
  2e-4 up to a quarter of the lag rate, ten times flatter than beta 5, which biased narrowband
  estimates by up to two sigma at 35 dB. (Normalising the weights to sum to one fixes only DC
  and makes wideband references worse.)
- Coarse rounds interpolate lags half a grid step apart; the last round uses lags one sample
  apart.
- A walk along a strongly coupled reference's ridge takes a step only if the exact value at the
  new centre is higher. Scoring the candidates needs an approximate correction for their
  frequency offset, and on its own that walked a sweep 250 samples off, 2 dB down.

The reported sigmas include 0.01 resolution cells for the numerical search, measured as the
scatter between methods above 35 dB.

**Refinement cost.** After the changes measured under ARM below, two ways to do less were
tried on the randomised test (the same 6000 seeds; each search is checked against the truth,
and scatter is the RMS error over the reported sigma, off sweep ridges), and timed on x86 (best
of eight runs, narrow and wide windows, with a signal):

| | failed seeds | scatter delay, freq | SNR error, RMS (earlier noise estimate) | time |
|---|---|---|---|---|
| 16 noise delays, 17 lags (before) | 0 | 0.740, 0.806 | 2.59 dB | 1 |
| 8 noise delays (default) | 0 | 0.744, 0.817 | 2.50 dB | 0.93 to 0.96 |
| 8 noise delays, 13 lags (`fast_refinement`) | 6 | 0.787, 0.818 | 2.50 dB | 0.89 to 0.91 |
| 11 lags | (8 failing checks in the unit tests) | | | |

Eight delays for the self-noise estimate made no difference the test can see (20000 seeds at
the default: none failed), and are the default. A 13-lag interpolator fails only at high SNR
(33 to 39 dB): its gain error up to a quarter of the lag rate is 4e-4, against 1.8e-4 with 17
lags, and moves the delay by two to three reported sigmas. It is the option
`plan_config::fast_refinement`.

**Sweeps.** Along the ridge of a strongly coupled reference (`flag_ridge`), noise makes local
maxima a few cells apart, and the correlation falls off linearly rather than quadratically. The
error along the ridge can then be several reported sigmas: its scatter is about
n / (2 sqrt(SNR)) samples, and the randomised test has seen 3.2 times that;
across the ridge the sigmas hold. Finding the global maximum along the whole ridge would cost
tens of milliseconds for long sweeps and is not done.

**Short references at high SNR.** Their own sidelobes can pass the threshold: a full-band
reference of 128 samples at 35 dB has sidelobes 17 dB above the noise somewhere in a large
window. With `first_detection` such a sidelobe, if nearer the centre, is what is found; it is
always weaker than the peak (`peak_policy::strongest` finds the peak).

**`int16` arithmetic.** The reference is stored as (r, i) and (-i, r), so both output parts are
plain dot products. It is scaled so that the absolute values in any run of 64 samples sum to at
most 65535; then no 32-bit accumulator can overflow whatever the samples are, and saturating
instructions are not needed. Sums widen to 64 bits after each run. Rounding the reference this
way costs 0.000001 dB (4 bits would cost 0.016 dB).

**Second thread.** Optional. The two sides of the centre go to two cores, in lockstep, so the
result is the same. It helps only when much of the window has to be visited.

## Despreading and tracking

One pass over the samples of a symbol computes all lags. The rotation times the conjugate
reference is formed once per sample and shared by the lags. The rotator is a single-precision
recurrence restarted from a double-precision phase every 64 samples. Direct summation beats an
FFT by far for the handful of lags that tracking needs, so there is no FFT path.

Carrier: second-order loop on the phase of the prompt value, with a four-quadrant detector in
training regions and a decision-directed one on data. Timing: first-order loop on the normalised
early-late difference. Whole-sample moves need the threshold to be exceeded for several symbols
in a row. The state is a plain struct; a run cut anywhere and continued is identical to an uncut
one.

`int16` samples are widened one symbol at a time into a buffer in L1 that serves all lags. This
is the one place samples are converted ahead of the kernel, and it costs 9 to 11 % (see below),
the upper limit of what converting inside the kernel could win back.

Tracking is a feedback loop from symbol to symbol, so one run is not split over cores. Give
separate streams to separate workers.

**Timing.** The correlation is linear between whole-sample lags, so a signal x samples late
gives a normalised early-late difference (|L| - |E|) / (|L| + |E|) of x (R(d-1) - R(d+1)) /
(2 R(d)), R the sampled waveform's autocorrelation and d the early-late distance; prepare
derives the gain from the chips (`timing_error_scale = 0`). It is p - d for chips of p
samples and an uncorrelated code, and moves by (1 + rho) / (1 - rho) for a code correlated
rho one chip away: up to 14 % for GPS C/A codes. That detector needs no phase lock, but noise
in |L| and |E| compresses it: a third of a sample read as 0.09 at 3 dB per symbol, and a GPS
loop lost weak satellites whose code drifted slowly. `timing_detector::coherent` projects
L - E on the decided symbol and divides by the running amplitude; noise enters with mean
zero, and the same case reads 0.33 (its 2 % of wrong decisions cost a few percent). One
symbol's error is then noisy, and `timing_error_clamp` must stay above that noise (a limit
of 1 cost a third of the delay there). `state::delay_rate` aids the loop: added after each
update, it predicts the next symbol, which leaves a first-order loop no lag behind a ramp
(0.14 samples without it in the test).

**Reported SNR** is amplitude squared over the variance about it, taken over the despread
symbols of the call, so it measures what the decisions saw, phase and timing errors included,
not the channel. The randomised test (`dsp_despread_stress`, 2400 seeds, 1031 runs clean
enough to judge for bit errors) puts it this far below the channel's symbol SNR, mean (RMS):

| loops | 10 to 15 dB | 15 to 20 dB | 20 to 25 dB | 25 to 30 dB |
|---|---|---|---|---|
| carrier | -0.5 (0.6) | -0.7 (0.8) | -0.9 (1.2) | -1.8 (2.3) |
| carrier and timing | | | -2.2 (2.8) | -4.1 (4.9) |
| timing only | | | -5.6 (6.4) | -9.5 (10.2) |
| neither | -2.4 (2.7) | -1.9 (2.4) | -4.6 (5.5) | -8.5 (9.5) |

Without the carrier loop the starting phase error stays, and without the timing loop the
fractional start offset: those losses are in the figures, as the test prints them.
On data symbols at low SNR it reads high instead, since the amplitude is taken after hard
decisions: noise alone reads about -3.4 dB (BPSK) or +2.4 dB (QPSK), and it is accurate from
about 5 dB (BPSK) or 8 dB (QPSK). Training symbols are close to unbiased. It is no lock test.

What it counts is mostly the starting phase error (the test draws up to 0.2 rad) while the
loop removes it: with the carrier loop, runs starting within 0.05 rad read 0.25 dB low and
those 0.1 to 0.2 rad off 1.6 dB low, and runs shorter than the loop's time constant (bandwidth
times symbols below 1) 3.8 dB low. `phase_error_rms` shows it.

## Turbo decoding

Codes are given by tap masks. A transition is numbered by its register word, which makes the
predecessors of state s always s/2 and s/2 + S/2; all states of a step are then computed side
by side with fixed shuffles, for any taps, from 8 states up. Smaller codes use scalar code.

Received metrics can come in any order: a table says what each one is, so puncturing,
repetition, tails and interleaving are data, not code. Inversion hypotheses flip signs while
loading. They are ranked by the best path metric of one forward pass each; the remaining ones
are tried only if the CRC fails.

The log-MAP correction log(1 + exp(-d)) is a degree-7 polynomial on [0, 8], error below 3e-4,
evaluated pairwise. Evaluating it as one chain (Horner) made the decoder 1.5 times slower, since
the recursions wait for its latency.

The forward metrics of the whole block are stored: 4 bytes times states times steps, 196 KB for
6144 bits, which fits the 1 MB L2 but not the 32 KB L1. A windowed recursion would fit L1; it is
not implemented, and whether it would gain anything on the target is not known.

Not supported: tail-biting termination.

## Compiler flags

The library's own targets are compiled with `-O3 -ffp-contract=fast -fno-math-errno
-fno-trapping-math`. Consumers inherit none of it. `DSP_TUNE_CPU=cortex-a72` adds `-mcpu`.

The table shows `llvm-mca` estimates of Cortex-A72 cycles for the code GCC 13 generates, per pass
through the loop. These are **static estimates that assume all data is in L1, not measurements**.

| | correlate `int16` (8 samples) | correlate `float` (2 samples, 4 delays) | FFT butterfly | despread, 3 lags (8 samples) | turbo max-log backward step |
|---|---|---|---|---|---|
| library flags | 9.1 | 9.1 | 45.1 | 46.1 | 30.1 |
| plus `-mcpu=cortex-a72` | 8.1 | 9.1 | 45.1 | 47.1 | 30.1 |
| plus `-march=armv8-a+simd -mtune=cortex-a72` | 8.1 | 9.1 | 45.1 | 47.1 | 30.1 |
| `-O3` only | 9.1 | 9.1 | 45.1 | 46.1 | 34.1 |
| `-mcpu`, contraction off | 8.1 | 22.0 | 54.0 | 69.0 | 48.1 |
| `-mcpu`, `-ffast-math` | 8.1 | 9.1 | 48.1 | 50.6 | 34.1 |
| `-mcpu`, library flags and `-fassociative-math` | 8.1 | 9.1 | 48.1 | 50.6 | 30.1 |

- **Fused multiply-add is the flag that matters**, up to 2.4 times. GCC contracts by default; the
  flag is there because other compilers are more cautious.
- **`-ffast-math` is out.** It gains nothing, since the kernels spell out their vector reductions,
  and it breaks the library: 9 of 42 test cases fail with it on x86 (slow ones left out),
  because the checks for NaN and infinity are optimised away. `-fassociative-math` undoes
  some fused operations and is no better.
- **`-mcpu`** makes a small difference, so it is opt-in. It ties the binary to that core type.
  Measured on Neoverse N2 with `-mcpu=native`: 1 to 3 % on the search, nothing on despreading
  or decoding.
- **Intrinsics or compiler?** The `int16` kernel uses NEON intrinsics (`smlal`, pairwise widening
  add): the compiler's version of the plain loop is estimated at 1.5 times the cycles. The float
  kernels, FFT and decoder are written with compiler vector types, the same source for NEON and
  SSE. AVX2 versions exist where they were cheap to add.
- **LTO and PGO**, measured on x86: between 12 % faster and 7 % slower, with no consistent pattern
  and other load on the machine. Hot loops are already whole functions behind one indirect
  call. LTO is an option, off by default; PGO is left to whoever builds the application.
- **Alignment and `restrict`.** Tables are aligned to 64 bytes. Samples cannot be, because any
  delay must be readable in place, so loads are unaligned. Vector code needs no `restrict`.
- **Prefetching**: none. Every loop reads a few sequential streams, the case hardware prefetchers
  handle; this has not been checked on the target.
- **Cache blocking**: a correlation block is at most 512 samples, shared by a group of delays, so
  samples and tables stay in L1.

By the same estimates, `int16` correlation is **not** faster than `float` on this core: the
widening multiply has one pipe, the float one two. Measured on Neoverse N2 and V3 (below) it is
1.7 to 1.9 times slower, so on AArch64 `automatic` converts `int16` input once and uses
`direct_float32`; on x86 the `int16` kernel stays (exact sums, no conversion). Four delays
sharing each reference load (`dot_i16_x4`) gained 14 % with AVX2 and nothing with NEON, where
the widening multiplies are the limit.

## Measurements

x86 laptop processor (2 cores, AVX2), GCC 13, one run of the programs in `bench/`, with light
other load. They compare methods with each other; they do **not** predict the target.

**Search**: 16384-sample reference, 4000-sample window, 1 kHz at 1 MHz, 18 dB, data across the
wrap. Microseconds to a result:

| method | backend | threads | at centre | 5 % of span away | 25 % away | 48 % away | no signal |
|---|---|---|---|---|---|---|---|
| direct_int16 | simd128 | 1 | 714 | 1797 | 6874 | 11724 | 11504 |
| direct_int16 | simd128 | 2 | 714 | 1343 | 4478 | 7155 | 6738 |
| direct_int16 | avx2 | 1 | 464 | 978 | 3634 | 5922 | 5669 |
| direct_int16 | avx2 | 2 | 463 | 848 | 2649 | 3921 | 6104 |
| direct_float32 | simd128 | 1 | 667 | 1645 | 6371 | 10890 | 10819 |
| direct_float32 | simd128 | 2 | 680 | 1328 | 4401 | 6954 | 6542 |
| direct_float32 | avx2 | 1 | 460 | 950 | 3379 | 5498 | 5131 |
| direct_float32 | avx2 | 2 | 461 | 826 | 2455 | 3610 | 3311 |
| spectral | simd128 | 1 | 660 | 959 | 2032 | 2989 | 2345 |
| spectral | simd128 | 2 | 686 | 846 | 2130 | 2959 | 1486 |
| spectral | avx2 | 1 | 552 | 849 | 1871 | 2761 | 2334 |
| spectral | avx2 | 2 | 582 | 746 | 1597 | 2042 | 1465 |

With the signal at the centre, `direct_int16` on simd128 spends roughly 170 us on the first group
of delays, 250 us on refining the peak, 130 us on working out the noise and rejecting ridges, and
10 % of the total on looking for a higher peak nearby (`guard_samples`).

Kernels, ns per complex multiply-accumulate, data in L1:

| backend | `int16` | `float`, already converted | converted once per 32 delays |
|---|---|---|---|
| reference | 0.319 | 1.993 | 1.963 |
| simd128 | 0.277 | 0.278 | 0.288 |
| avx2 | 0.142 | 0.118 | 0.127 |

**Despreading**: 64 chips of 4 samples, three lags, both loops on:

| backend | `float`, ns per sample | `int16`, ns per sample |
|---|---|---|
| reference | 63.6 | 63.7 |
| simd128 | 2.19 | 2.44 |
| avx2 | 1.47 | 1.60 |

**Turbo**: 8 states, rate 1/3, 6144 bits, 8 full iterations:

| | reference, Mbit/s | simd128, Mbit/s |
|---|---|---|
| log-MAP | 0.09 | 1.27 |
| max-log | 0.58 | 4.03 |

The same source built with fused multiply-add for x86 ran log-MAP 1.4 times faster. Failed blocks
out of 200 (1024 bits, at most 8 iterations):

| Eb/N0 | 0.4 dB | 0.8 dB | 1.2 dB | 1.6 dB |
|---|---|---|---|---|
| log-MAP | 35 | 1 | 0 | 0 |
| max-log | 65 | 1 | 0 | 0 |

### ARM

The CI runs the same programs on GitHub's arm64 runners, which have been Neoverse N2 and V3
cores (4 cores, GCC 13, library flags, no `-mcpu`). One run each, on shared machines; the
benchmark output is kept as a CI artifact.

| | Neoverse N2 | Neoverse V3 |
|---|---|---|
| kernel, `int16`, ns per complex MAC | 0.307 | 0.327 |
| kernel, `float`, converted once per 32 delays | 0.172 | 0.201 |
| search at centre, `direct_int16` / `direct_float32` / `spectral`, us | 698 / 617 / 682 | 685 / 619 / 655 |
| search 48 % away, same, us | 11974 / 7050 / 2769 | 12039 / 7996 / 2608 |
| search, no signal, two threads, `spectral`, us | 1489 | 1366 |
| despread, 3 lags, `float` / `int16`, ns per sample | 1.88 / 2.21 | 1.86 / – |
| turbo 6144 bits, 8 iterations, log-MAP / max-log, Mbit/s | 1.38 / 4.18 | 1.45 / 4.33 |

The narrow-window case (40 delays) at centre: `direct_float32` 617 us, `spectral` 680 us,
`direct_int16` 698 us, and `automatic` takes `direct_float32`. Most of that is fixed cost:
refinement and the noise estimate, not the scan.

That fixed cost is kernel work, not overhead: profiled on Neoverse N2 (gprof, CI job
`profile`), the float loop ran at its two-pipe limit, and two thirds of its calls were
the self-noise estimate measuring its 16 delays one per four-lane call. With four delays
per call, the surface's frequency collapse in float vectors and the reference tables
built without a zero pass, Neoverse V3, one thread, before -> after:

| | at centre | 5 % of span away | narrow window, `automatic` |
|---|---|---|---|
| `direct_int16` | 677 -> 513 us | 1852 -> 1686 us | |
| `direct_float32` | 599 -> 438 us | 1320 -> 1156 us | 600 -> 438 us |
| `spectral` | 646 -> 484 us | 909 -> 744 us | |

Searches without a signal do not refine and are unchanged. x86 (AVX2) does the same work
about three times faster per multiply-accumulate, which is the remaining gap.

The float turbo decoder is limited by vector throughput (two 128-bit pipes here); running
its forward and backward recursions interleaved, as two independent chains, gained nothing on
x86 and was not kept there. The 16-bit pass below does interleave them.

**16-bit max-log (`fixed_point`).** Path metrics in int16, the eight states of an 8-state code
in one vector, for one or two parity bits per step (three on x86). Per half iteration the
inputs are scaled so that the level that matters fills the range: clip_ratio (64) times the
mean non-zero parity magnitude, taken a second time without the values beyond the first
limit. Larger inputs (a known bit given as a huge metric) are clipped, and what clipping
removed is added back to their posteriors; scaling by the largest input instead rounded every
other metric to 0 when one was 3000 times the rest, and all blocks failed. Metrics are
renormalised every 4 steps and adds saturate; an independent bit-exact test (`turbo.exact`)
found the pass equal to unbounded integer arithmetic on every 8-state code and lengths 1 to
700, so nothing saturates in practice. The forward and backward recursions run interleaved,
each storing half the block, and the outputs are formed while each finishes the other half.
On NEON a step's 4 or 8 distinct branch-metric sums are computed once and each vector of
eight is one table lookup.

Accuracy: the same block error rate as float max-log from 40 to 6144 bits; decisions agree on
all but a few blocks in a thousand at the waterfall, and after one iteration reliabilities
differ from float by under 1 % of the block's largest. Speed at 6144 bits, rate 1/3 (CI, one
run each): Neoverse N2 5.6 to 6.0 against 4.2 Mbit/s for float max-log; Neoverse V3 about the same
as float (3.9 to 4.6 against 4.3, run to run); x86 (Xeon, AVX2) no faster than float. So
it pays on cores with few or narrow float pipes, and is off by default.

## Testing

- Search: against a brute-force double-precision search that shares no code with the library.
  Same decision, power within 0.1 dB, wrap cases, false-alarm rate.
- Despreading: kernels against the defining sum; loops against their theoretical noise bandwidth;
  bit error rate against theory; drift, resume, every split near a symbol boundary.
- Turbo: the recursions against the sum over all possible inputs of short blocks, to 1e-9; an
  independent shift-register encoder; published CRC check values.
- All: allocation counting, deadlines, cancellation, invalid arguments, concurrent callers.
- Test signals are the same on every architecture: each random draw is its own statement,
  since C++ leaves the order of function arguments unspecified (GCC orders them differently on
  x86-64 and AArch64). x86 and ARM runs test the same inputs and should give the same results
  to rounding. The examples are built and run as tests too. Among them, the GPS receiver
  (`example.gps`, `example.gps.2bit`, `example.gps.file`; examples/gps/README.md) checks the
  search and the despreader on 60 s of made-up GPS L1 signal from 6 or 7 satellites. Every
  satellite of 37 dB-Hz or more is found, with no false detections. Tracked C/N0 is within
  1 dB of theory, including quantisation and the other satellites' share of the noise.
  The run has no bit errors, no loss of lock, and pseudorange bias and scatter at theory.
  The 3D error is within three times the prediction from geometry and theory. On
  20 skies the scatter measured 0.96 of theory and the 3D error 0.98 of its prediction.
- Search, randomised (`dsp_caf_stress first count`; ctest runs 12 seeds): each seed draws a
  waveform (shaped symbols, full band, sweep), length, windows, signal or none at 21 to 40 dB,
  `int16` or `float`, and a wrap position, then runs every method on every backend. Checks: no
  false detection without a signal; detection with one, within six sigmas of the truth (along
  a sweep's ridge, see above); a first detection off the truth must be a weaker sidelobe of
  what `strongest` finds; methods agree within two sigmas; repeated and two-thread calls are
  bit-identical. 50000 seeds: 1 failure, two methods 2.2 sigmas apart at 39 dB (the
  numerical search error at very high SNR, see Refinement accuracy). The previous version failed 1338 of them with the
  same checks, one with a crash (an unallocated buffer in the reference method).
- The reference method measures noise with a strong peak's full frequency sidelobes, which the
  block sums of the fast methods attenuate, so its SNR is not compared.
- Despreading, randomised (`dsp_despread_stress`): codes of 8 to 255 chips at 1 to 6 samples,
  up to 8 sequences, random training and data regions, BPSK or QPSK, up to 8 lags, either loop
  on or off, frequency offset, drift, -5 to 30 dB per symbol, `int16` or `float`, a wrap, and
  up to three cuts. Checks: backends against the reference as in the table above; a run cut
  and continued on a later view equals one run, bit for bit; repeated runs are identical; no
  bit errors where the channel allows it (at least 14 dB, 20 dB with drift or timing loop, the
  timing loop's lag on a drift, about drift / (4 B), within half the early-late detector's
  linear range min(d, T - d) and its error clamp, counting the losses no loop removes: the
  starting phase error without a carrier loop, the fractional start without a timing loop). 60000 seeds: 0 failures. The
  only change needed was the tolerance on soft values, 1e-4 to 2e-4, for a -4 dB channel
  with a wide carrier loop.
- Turbo, randomised (`dsp_turbo_stress`): block sizes 40 to 1540, two constituent codes of
  memory 2 to 6 with one or two parities (random taps, or primitive feedback), random
  interleaver and termination, the standard layout or a punctured, shuffled one with
  repetitions and filler, either sign, inversion groups with one inverted, either algorithm, 1
  to 10 iterations, every stopping rule, CRC of 0 to 32 bits, `int16` or `float`, a wrap.
  Checks: the reference backend as in the table; `int16` decodes exactly as the same integers
  given as `float`; repeatable; at 7 dB and above a code from primitive polynomials with a CRC
  decodes, with the right inversion hypothesis. 50000 seeds: 0 failures. Random taps alone
  can make codes that fail at 7 dB (1 + D^2 = (1 + D)^2 as feedback, say); they are only
  compared, not required to decode.

## Not verified

- **Nothing has been timed on a Cortex-A72 class core**, the tuning target. ARM timings come from
  Neoverse N2 and V3 (wider, out-of-order cores with larger caches); the `llvm-mca` estimates
  above are the only figures for the A72.
- The choice `automatic` makes between search methods rests on operation counts checked on x86
  and the Neoverse runs, not on the target.
