# Recording GPS L1 yourself

Receive only: this records the GPS signals that fall on everyone's roof. Nothing transmits.

## What is needed

- A USB receiver that records complex baseband at 2.046 Msps around 1575.42 MHz as
  interleaved unsigned 8-bit I/Q, with a temperature-compensated oscillator (about 1 ppm)
  and a bias supply for the antenna on its input. With 1 ppm the frequency error stays
  within about ±1.6 kHz, inside the default search of ±7 kHz. Receivers with a plain
  crystal drift by tens of ppm: widen the search with `--doppler 60000` and expect a slow
  start.
- An active GPS antenna (3 to 5 V, powered through the coax): a passive one is too weak.
- Any computer with a USB port.

## Where

Outdoors, or on a window sill facing open sky. Put the antenna flat with its top up, on
a metal plate if you have one (a baking tray will do). Walls and the roof take 10 to
20 dB, and the receiver needs about 37 dB-Hz.

## Record 60 seconds

With the recorder that comes with the receiver's driver, set:

- centre frequency 1575420000 Hz;
- sample rate 2046000: two samples per C/A chip. The receiver needs exactly this rate;
  check the rate the driver really set;
- tuner gain so that the noise fills tens of the 256 levels without clipping (30 to
  50 dB is typical);
- the antenna bias supply on;
- 122760000 samples: 60 s, a file of 245 MB of interleaved unsigned 8-bit I/Q.

Check the noise level quickly with `od -An -tu1 -N 2000000 gps.u8 | tr -s ' ' '\n' | sort -n | uniq -c`:
it should look like a bell around 127, a few tens wide.

## Receive it

```sh
cmake -S . -B build && cmake --build build -j --target dsp_example_gps
./build/examples/dsp_example_gps --file gps.u8
```

It lists the satellites it finds (C/N0, Doppler), tracks them, prints bit sync, frame
sync and ephemeris as they come (the ephemeris takes 18 to 36 s), and once four
satellites have one, a position each second. Options: `--seconds S` to read less,
`--doppler HZ` (full width of the frequency search), `--bits 2` for the packed 2-bit
format that `--write` produces.

Nothing found? Check the antenna's bias supply (an active antenna draws 10 to 20 mA),
the sky view, and the gain. A receiver without a compensated oscillator needs
`--doppler 60000`.

## What to expect

On the made-up signals, with the same settings, the receiver finds every satellite of
37 dB-Hz or more and fixes to about 2 m. A real sky adds what the generator leaves out:
the ionosphere (several metres, not corrected here), a troposphere (corrected with a
simple model), multipath, and a front-end filter whose correlation shape differs from
the ideal one the code-phase fit assumes (README.md, "Limits"). Expect tens of metres
until those are dealt with. No real recording has been through the receiver yet.
