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
`decode.cpp`. ctest runs them.

[examples/gps/](examples/gps) is a larger one: a GPS L1 C/A receiver on made-up signals
(search, tracking, navigation message, position fix), checked step by step against the
truth and against theory. It also reads recordings from a real RTL-SDR;
[RECORDING.md](examples/gps/RECORDING.md) covers buying the hardware (under $100) and
recording.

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

## Choosing an implementation at run time

Every configuration has a `simd` field: `automatic`, `reference`, `simd128` (NEON or SSE2) or
`avx2`. `dsp::parse` turns a name from a settings file into that value and
`dsp::available` says whether this machine can run it. The search also has `how` to pick its
method. To compare with an implementation of your own, run both behind the same call and
switch on that setting; statuses and bits are comparable exactly, floating-point values to the
tolerances in DESIGN.md.
