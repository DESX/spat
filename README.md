# dsp

Three receiver building blocks for software-only signal processing, in C++17 with no
dependencies beyond the standard library and threads:

| Component | CMake target | What it does |
|---|---|---|
| Synchronisation | `dsp::caf` | Finds a known complex waveform in received samples at an unknown delay and frequency offset (cross-ambiguity search), and stops as soon as it is found |
| Despreading | `dsp::despread` | Correlates samples with known per-symbol sequences while tracking carrier and timing; gives symbols, soft metrics and bits |
| Turbo decoding | `dsp::turbo` | Iterative decoder for parallel-concatenated convolutional codes with configurable taps, interleaver, puncturing and CRC |

The components are independent: use one, or all. They share only `dsp::core` (views,
status codes, deadlines, SIMD and FFT helpers).

- **No copies.** Samples are read in place through a two-part view of a circular buffer, as
  interleaved complex `int16` or complex `float`. Only a stretch that straddles the wrap is
  gathered into a small scratch buffer.
- **No allocation** while processing. Plans are prepared once, are immutable, and can be
  shared by threads; each caller brings its own workspace.
- **Every fast path has a slow twin.** A scalar reference implementation sits next to the
  optimised one and is selected with the same setting, which also makes it easy to compare
  against your own implementation.
- **Bounded time.** Every call takes a deadline and a cancellation flag.

Tuned for AArch64 cores of the Cortex-A72 class. x86-64 (SSE2, AVX2) and plain scalar builds
are supported too. [DESIGN.md](DESIGN.md) explains the decisions and lists what was measured,
what was only estimated, and what has not been verified.

## Build

```sh
cmake -S . -B build && cmake --build build -j
ctest --test-dir build -j2
./build/caf/dsp_caf_bench      # likewise despread/, turbo/
```

| Option | Default | |
|---|---|---|
| `DSP_BUILD_CAF`, `DSP_BUILD_DESPREAD`, `DSP_BUILD_TURBO` | on | components |
| `DSP_BUILD_TESTS`, `DSP_BUILD_BENCH`, `DSP_BUILD_EXAMPLES` | on if top level | |
| `DSP_TUNE_CPU` | empty | `-mcpu` value for this library only, e.g. `cortex-a72` |
| `DSP_LTO` | off | link-time optimisation |
| `DSP_FORCE_SCALAR` | off | leave out all SIMD code |

In another project:

```cmake
add_subdirectory(dsp)            # or FetchContent
target_link_libraries(app PRIVATE dsp::caf dsp::turbo)
```

Consumers inherit include paths and the C++17 requirement, never compiler flags.

## Use

All three follow the same steps: prepare a plan, make a workspace, process. `prepare`
returns an `expected<T>` holding either the object or a status and a message.

Complete programs for each, with synthetic signals and a check of the answer, are in
[examples/](examples): `find.cpp`, `despread.cpp` (in two calls, as samples arrive) and
`decode.cpp`. `receiver.cpp` uses all three in a row, see
[below](#the-three-blocks-together). ctest runs them.

[examples/gps/](examples/gps) is a larger one: a GPS L1 C/A receiver on made-up signals
(search, tracking, navigation message, position fix), checked step by step against the
truth and against theory. It also reads real 8-bit I/Q recordings;
[RECORDING.md](examples/gps/RECORDING.md) covers what the front end needs and how to
record.

### Find a waveform

```cpp
#include "dsp/caf.hpp"

dsp::caf::reference_config rc;
rc.sample_rate_hz = 1e6;
auto ref = dsp::caf::reference::prepare(dsp::ring_view<dsp::cs16>(waveform), rc);

dsp::caf::plan_config pc;
pc.freq_span_hz = 1000;          // search +-500 Hz
pc.typical_time_span = 4000;     // helps choose the fastest method
auto plan = dsp::caf::plan::prepare(*ref, pc);
auto ws = plan->make_workspace();

// A circular buffer, read in place across the wrap.
auto samples = dsp::cbuf_view::from_ring(ring.data(), ring.size(), read_index, count);

dsp::caf::search_request rq;
rq.time_center = 2100;           // samples from the start of the view
rq.time_span = 4000;
rq.min_snr_db = 13;
rq.control = dsp::run_control::within(std::chrono::milliseconds(20));
auto found = plan->search(samples, rq, *ws);
if (found) use(found.delay, found.freq_hz, found.amplitude, found.delay_sigma);
```

### Despread and track

```cpp
#include "dsp/despread.hpp"

const dsp::despread::region regions[] = {{dsp::despread::region::kind::training, 32},
                                         {dsp::despread::region::kind::data, 968}};
dsp::despread::config c;
c.chips = chips;                 // sequence_count * chips_per_symbol complex values
c.sequence_count = 8, c.chips_per_symbol = 64, c.samples_per_chip = 4;
c.regions = {regions, 2};
c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3;
c.early_lag = -1, c.late_lag = 1;
c.carrier_bandwidth = 0.01, c.timing_bandwidth = 0.005;   // per symbol
c.timing_error_scale = 3;
auto plan = dsp::despread::plan::prepare(c);
auto ws = plan->make_workspace();

std::vector<float> soft(plan->info().bits);
dsp::despread::outputs out;      // only what is set gets written
out.soft = soft;
dsp::despread::state state;      // where to start: sample, phase, frequency
auto r = plan->run(samples, state, out, {}, *ws);
// Out of samples: r.code is insufficient_input and r.final continues the run later.
```

### Decode

```cpp
#include "dsp/turbo.hpp"

dsp::turbo::config c;            // default taps: 8 states, 1+D^2+D^3 and 1+D+D^3
c.block_size = 1024;
c.interleaver = interleaver;     // permutation of 0..1023
auto layout = dsp::turbo::make_layout(c);   // or any order of your own
c.layout = layout;
c.crc = {16, 0x1021, 0xFFFF};
auto plan = dsp::turbo::plan::prepare(c);
auto ws = plan->make_workspace();

std::vector<std::uint8_t> bits(plan->info().payload_bits);
dsp::turbo::outputs out;
out.accepted = bits;
auto r = plan->decode(dsp::ring_view<float>(metrics), out, {}, *ws);
if (r.classification == dsp::turbo::verdict::accepted) use(bits);
```

## The three blocks together

[examples/receiver.cpp](examples/receiver.cpp) is a whole receiver. It makes its own
recording (a burst of 61 characters, weaker than the noise, at an unknown time, frequency
and phase, sent by a clock 20 ppm slow), then finds, despreads and decodes it:

```
$ ./build/examples/dsp_example_receiver
SNR -20.0 dB per sample, -1.9 dB per symbol
  sent:     burst at sample 4546.78, -181.03 Hz
  find:     sample 4546.87 +- 0.10, -177.84 +- 5.56 Hz, 19.3 dB
  despread: 1676 symbols, timing moved 2 times, 14.7 % of coded bits wrong
  decode:   accepted after 3 half iterations
  text:     "Three blocks, one receiver: found, despread and decoded.     "
```

At -23.5 dB it still finds the burst, but the CRC fails and it prints no text; at -30 dB it
finds nothing. (Times are left out above.) Give it noise levels of your own as arguments.

| Block | What it does here | Use it when | You do not need it when |
|---|---|---|---|
| `dsp::caf` | Finds 128 known symbols (8192 samples) among 20000 start times and +-500 Hz; gives time, frequency, phase, amplitude and noise | You know a stretch of the signal but not when it arrives or how far off its carrier is | Time and frequency are already known to a fraction of a chip and of 1 / duration: start the despreader there |
| `dsp::despread` | Turns every 64 samples into one soft value, and follows the carrier and the clock | Each symbol is a known chip sequence, and the signal lasts long enough for phase or timing to drift | The signal is one known waveform and nothing else: the search has already given its amplitude |
| `dsp::turbo` | Turns 1548 soft values, one in seven with the wrong sign, into 488 correct bits, or says it cannot | The sender used such a code, and errors must be repaired without asking again | The data is not turbo coded, or symbols are strong enough to use the despreader's hard bits |

**Sensitivity**, from `dsp_example_receiver --sweep 1000 ...`, 1000 bursts per line, in percent.
SNR is per sample over the full 1 MHz; add 18 dB for a symbol of 64 samples, 23 dB for Eb/N0.
"Decoder alone" gets the same blocks at the same SNR with perfect timing, phase and scale.

| SNR | found | coded bits wrong | text received | decoder alone |
|---|---|---|---|---|
| -19 dB | 100 | 12.5 | 100 | 100 |
| -20 dB | 100 | 15.5 | 99.7 | 100 |
| -20.5 dB | 100 | 17.3 | 97.6 | 100 |
| -21 dB | 100 | 19.4 | 83.6 | 99.9 |
| -21.5 dB | 100 | 21.6 | 47.3 | 100 |
| -22 dB | 99.7 | 24.1 | 12.5 | 97.5 |
| -23 dB | 96.5 | 29.8 | 0 | 18.9 |
| -24 dB | 77.2 | 34.5 | 0 | 0 |
| -25 dB | 50.6 | 38.9 | 0 | 0 |

- No wrong text was ever accepted, and 3000 recordings with practically no signal
  (-60 dB) gave no false find at the example's 14 dB threshold. At 13 dB there were 16.
- Tracking costs about 1.5 dB: the receiver needs -20.5 dB for what the decoder alone does at
  -22. Symbols this weak make noisy loops, so the example's are narrow, and its
  `timing_error_scale` is four times the strong-signal value. With the usual value the loop
  never noticed the clock error, and only 29 % of texts came through at -20 dB.
- The search has 2 to 3 dB to spare. A training stretch of half the length would cost it 3 dB.

**Speed.** One thread, from the benchmarks in the CI run of 2026-12-25 (one run each on shared
virtual machines whose load is not known):

| | x86-64, AVX2 (Xeon 6973P-C) | AArch64 (Neoverse N2) |
|---|---|---|
| Search, 16384-sample reference, 4000 delays, 1 kHz: signal at centre / at the edge / none | 0.29 / 1.6 / 1.4 ms | 0.47 / 2.5 / 2.4 ms |
| Despread `int16`, 3 lags, both loops | 0.99 ns per sample | 2.2 ns per sample |
| Turbo, 512 bits, log-MAP, 8 full iterations | 1.9 Mbit/s | 1.4 Mbit/s |

The example prints the time of each stage. It has not been timed on a quiet machine; on a
desktop i9-13900 with more work queued than it has cores (load 45 on 32 threads) the median
for one -20 dB recording was 12 ms to find, 0.9 ms to despread and 0.14 ms to decode, and
20 ms to search the whole window in vain. Take these as upper bounds. The burst itself lasts
107 ms. The search dominates, so narrow its window with whatever you know.

## Choosing an implementation at run time

Every configuration has a `simd` field: `automatic`, `reference`, `simd128` (NEON or SSE2) or
`avx2`. `dsp::parse` turns a name from a settings file into that value and
`dsp::available` says whether this machine can run it. The search also has `how` to pick its
method. To compare with an implementation of your own, run both behind the same call and
switch on that setting; statuses and bits are comparable exactly, floating-point values to the
tolerances in DESIGN.md.
