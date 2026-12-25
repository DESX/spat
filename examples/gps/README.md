# A GPS L1 receiver on made-up signals

`dsp_example_gps` is a small GPS L1
C/A receiver built on spat's search (`dsp::caf`) and despreader (`dsp::despread`). It
needs no hardware. It invents a sky, generates the recording a front end would make of
it, receives that recording, and checks every step against the truth and against theory.
With `--file` it reads a real recording instead. [RECORDING.md](RECORDING.md) covers what
the front end needs and how to record. Receive only.

```sh
./build/examples/dsp_example_gps                      # 60 s, 8-bit, seed 1
./build/examples/dsp_example_gps --bits 2 --seed 7    # 2-bit samples, another sky
./build/examples/dsp_example_gps --cn0 -3             # every satellite 3 dB weaker
./build/examples/dsp_example_gps --write sky.u8       # also keep the recording (245 MB)
./build/examples/dsp_example_gps --file sky.u8        # receive a recording
GPS_TRACE=22 ./build/examples/dsp_example_gps         # PRN 22's loops, once a second
```

ctest runs it three times: `example.gps` (8-bit), `example.gps.2bit`, and
`example.gps.file`, which writes 4 s to a file, receives the file and deletes it. A run
takes about 20 s, three quarters of it spent generating the signal.

## The made-up sky (`simulate.hpp`)

- 24 satellites in six planes: Keplerian orbits with small harmonic terms, satellite
  clock offsets and group delays. PRNs, IODEs, the week and the time are drawn from the
  seed.
- Each satellite broadcasts its own ephemeris in LNAV subframes 1 to 3: real word layout,
  scale factors and parity, TLM, and a HOW with the TOW count. Subframes 4 and 5 carry
  filler. The generator places the satellites with the decoded, quantised ephemeris, so
  a correct receiver must land on the invented position.
- The receiver sits still at 47 N, 8 E, 500 m (ECEF, so the Earth's rotation counts).
  Its crystal is 0.8 ppm off, which gives 1260 Hz of carrier offset and a matching code
  drift, and its clock starts 237 µs off.
- Every signal property follows from one function per satellite: the satellite clock time
  at reception, tau, from the light-time equation, the satellite clock and the receiver
  clock. Code phase, nav bit and carrier phase, 2 pi f_L1 (tau - t_receiver), all come
  from it. So Doppler, code Doppler and clock drift agree exactly.
- Satellites above 10 degrees are received at 37 + 11 sin(elevation) dB-Hz (37 to
  48 dB-Hz).
- Samples: 2.046 Msps complex, with each sample integrating the chip waveform over its
  own duration. They are quantised as a low-cost 8-bit USB receiver does (unsigned 8-bit, noise sigma
  24 LSB) or as a GNSS front end does (2-bit sign and magnitude, threshold at 1 sigma).
- Not modelled: ionosphere, troposphere, multipath, motion, front-end filter shapes, and
  such a receiver's DC offset and I/Q imbalance.

## The receiver (`receiver.hpp`)

1. **Search.** A cold search of all 32 PRNs with `dsp::caf`: an 8 ms reference of
   repeated code, one code period of delay, ±7 kHz. It runs in two windows 10 ms apart
   and keeps the stronger. At most one of them holds a data-bit edge; one that did put
   the Doppler 90 Hz off. The threshold is 14 dB. A detection within 3 dB of it must show
   again in a narrow search 20 code periods later.
2. **Tracking.** One `dsp::despread` plan per PRN: 1023 chips, 2 samples per chip, lags
   -1, 0, +1, BPSK data regions of 20 symbols (one nav bit, 20 ms) per call. The
   despreader runs the carrier loop: 50 Hz for the first 0.5 s, then 15 Hz. The code loop
   runs between calls through the public state (`state.delay`, `state.sample`). It is
   first order, 10 Hz then 2 Hz, uses a coherent discriminator Re(L - E)·sign/A, and is
   carrier aided: the tuner and the sampler share one crystal, so the code drifts by
   -2046 f_D / (f_L1 + f_D) samples per millisecond.
3. **Navigation data.** Bit sync from a histogram of sign changes. Bits are sums of 20
   prompts. Frame sync needs a preamble of either polarity whose TLM and HOW pass parity,
   confirmed by the next subframe with the next TOW. Then the subframes are decoded and
   the ephemeris is assembled with matching IODE and IODC.
4. **Pseudoranges.** Once a second, the code phase is fitted to the 1000 symbols around
   the measurement: a least-squares fit of the early, prompt and late values to the
   correlation shape of that PRN, with the carrier-predicted drift. From the anchor (the
   TOW of a subframe at a known symbol) the fit gives the satellite's transmit time.
5. **Fix.** Least squares for position and clock, with satellite clock, relativistic and
   group-delay corrections and the Earth's rotation during the flight. For real
   recordings it also applies a simple tropospheric model.

## Results against theory

20 runs on build01 (x86-64), seeds 1 to 10, 8-bit and 2-bit: 138 channels, 6 or 7
satellites a sky, 37 to 48 dB-Hz.

| Quantity | Theory | Measured |
|---|---|---|
| Quantisation loss, 2-bit against 8-bit (same sky and noise) | 0.55 dB (2-bit, 1 sigma threshold) − 0.001 dB (8-bit) | 0.54 ± 0.05 dB |
| Tracked C/N0 against the expected value (1) | 0 | +0.13 ± 0.14 dB |
| Search SNR against C/N0 · 8 ms, less the losses (1) | 0 | +0.5 ± 0.6 dB (2) |
| Search delay and Doppler errors | within the reported sigmas | mean 1.2 and 0.7 sigma, max 3.9 and 3.1 |
| Satellites of 37 dB-Hz or more found, false detections | all, none | all, none |
| Losses of lock in 60 s | none | none |
| Nav bit errors | about 0 (Eb/N0 ≥ 20 dB) | 0 of 391 523 |
| Pseudorange scatter, coherent fit over 1 s (3) | σ² = 1 / (C/N0 · 1 s) samples² | 0.96 of theory (median 0.95, max 1.34) |
| Pseudorange bias | 0 | 0.8 standard errors RMS |
| Pseudorange scatter, coherent code loop B = 2 Hz | σ² = 2B / (C/N0) samples² | 0.97 of theory |
| 3D position error, RMS over 59 fixes | from the geometry and the σ above | 0.98 of the prediction (0.88 to 1.14); 2.0 to 2.5 m |
| Receiver clock drift | 0.800 ppm | 0.800 ppm |

(1) Expected: the true C/N0, minus the quantisation loss; minus the other satellites'
share of the noise floor, 10 log10(1 + Σ_j C_j Tc / N0), about 0.5 dB with six others;
minus the prompt's loss to the code offset within a sample. Without the second term the
measured C/N0 sat 0.5 dB low (2.4 dB with all satellites 8 dB stronger).
(2) The larger of two noisy windows is biased upward.
(3) In samples, at the C/N0 of the correlation peak. One sample is 146.5 m.

Two satellites near a whole multiple of 1 kHz apart in Doppler scatter more. PRN 13
against PRN 22 differ by 1997 Hz, and PRN 30 against PRN 15 by 3999 Hz. The C/A
cross-correlation of the stronger satellite then beats too slowly to average out over
1 s: 1.6 instead of 1.4 m, and up to 1.8 times theory with all satellites 8 dB stronger.
That is real-world physics, not a fault of the receiver.

Cost, measured inside the runs on build01 while the load average was 31 to 47 on 32
cores, so these are upper bounds:

- Tracking: 1.7 to 2.7 ns per sample per channel (3 lags), 0.35 to 0.55 % of one x86
  core per channel, about 4 % for 8 channels.
- The cold search of 32 PRNs over ±7 kHz in two windows: 1.3 to 1.8 s.

None of this was measured on a small ARM board. Eight channels would take a quarter of a
Cortex-A72 core only if it were about six times slower per sample than this x86 core.

## What this found about the library

The library has since taken up the first three: `timing_detector::coherent` keeps the
detector's gain on weak signals (with it, `--code-loop despreader` holds every satellite of
`--seed 8`, 2.01 m against 2.05 m predicted), `timing_error_scale = 0` derives the gain from
the chips, and `state::delay_rate` is the aiding input. The example uses the first two; its
own code loop still writes `state.delay` between calls. As found:

1. **The despreader's timing loop loses weak satellites whose code drifts slowly**
   (`--code-loop despreader` shows it, for example on `--seed 8`: PRN 29 at 39 dB-Hz with
   a Doppler of -44 Hz is lost after 19 s). The loop averages the noncoherent
   (|L| - |E|) / (|L| + |E|). Noise in |E| and |L| (at 39 dB-Hz each has about 3 dB of SNR
   per symbol) compresses that average to about half the true offset. The estimate then
   levels off near 0.5 samples and never reaches `adjust_threshold` (0.6), so the pointer
   never moves while the true offset walks past one sample and the correlation is lost.
   Fast-drifting satellites survive only because carrier aiding between calls pushes the
   delay past the threshold. The same compression scales the despreader's delay as a
   measurement: on `--seed 1` its pseudoranges scatter 1.0 to 2.6 times their theory
   (10 m against 3.9 m at 37 dB-Hz) and carry biases up to 18 m. Possible remedies: a
   coherent detector option for data regions (the decision is already there for the
   carrier), or an aiding input for the code rate.
2. **The early-late gain depends on the code.** With chips sampled twice, the
   correlation between whole-sample lags is linear, and at one sample it is
   (1 + rho_1) / 2, where rho_1 is the code's autocorrelation one chip away. For the C/A
   codes rho_1 is -1, -65 or +63 / 1023 depending on the PRN, so
   (|L| - |E|) / (|L| + |E|) = x (1 - rho_1) / (1 + rho_1): up to 14 % off with
   `timing_error_scale = 1`, which here meant up to 8 m of code-phase error. The example
   sets the scale per PRN. The despreader could derive it from the chips at prepare time.
3. **No aiding input.** Carrier aiding of the code, standard in GNSS receivers, takes
   writing `state.delay` between calls, and the error that leaves inside a call has to
   be worked out by hand (r/g - rN/(1 - (1-g)^N) for the first-order loop). A per-call
   code-rate input would remove both.
4. **The search** (`dsp::caf`) found every satellite at the expected SNR, with delay and
   Doppler errors within the reported sigmas when no bit edge falls in the window. Before
   the confirmation step there was one false detection at 14.1 dB, near the edge of the
   Doppler span, in about 380 searches with independent noise. The documented estimate,
   M·exp(-10^(min_snr_db/10)), gives about 1e-5 per search for this window. Whether it
   was noise or another satellite's cross-correlation was not investigated. The example
   now confirms weak detections.

## Limits

- The code-phase fit assumes the ideal correlation shape of chips integrated over each
  sample. A real front end's filter rounds the peak, so on real recordings expect an
  error of a few metres that depends on the code offset, until the shape is measured from
  the data or the filter is modelled.
- No ionosphere correction (Klobuchar parameters from subframe 4 page 18 are not
  decoded), no carrier smoothing, no velocity, no re-acquisition after a loss of lock.
- `--file` has only received recordings this program wrote. No real recording has been
  through it yet.
