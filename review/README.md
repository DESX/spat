# Review of the 16-bit turbo decoder and the despreader, 2026-12-24

Programs behind the findings; not part of the build. `sh review/run.sh` builds them in `build-rev/`.

- `bler`: block error rates of float, 16-bit and log-MAP against the plain decoder in `turbo/tests/plain.hpp`
- `outliers`, `shortened`: a few metrics far above the rest
- `despread_loop`: loop bandwidth as closed by `plan::run`, long symbols, SNR and lock at low SNR
- `proto_siso_i16.cpp`: prototype of a clipped scale (allocates; it shows the method, not the final code)

`turbo/tests/test_exact.cpp` is a permanent test: the 16-bit pass equals unbounded integer arithmetic.
