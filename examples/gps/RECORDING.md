# Recording GPS L1 yourself, for under 100 dollars

Receive only: this records the GPS signals that fall on everyone's roof. Nothing transmits.

## What to buy

| Part | Example | Price (when checked, Dec 2026) |
|---|---|---|
| RTL-SDR dongle with a TCXO and a bias tee | RTL-SDR Blog V4 (https://www.rtl-sdr.com/buy-rtl-sdr-dvb-t-dongles/) | $37.95 |
| Active GPS antenna, 3 to 5 V, SMA plug | Adafruit 960 (https://www.adafruit.com/product/960) | $21.50 |
| A computer with a USB port | any laptop, or a Raspberry Pi 4 (from $35) | |

The V4 matters for two reasons. Its 1 ppm TCXO keeps the frequency error within about
±1.6 kHz, inside the default search of ±7 kHz. Its bias tee feeds the antenna's
amplifier through the coax, and a passive antenna is too weak for this. Older dongles
with a TCXO and a bias tee (Blog V3) work too. Dongles without a TCXO drift by tens of
ppm; widen the search with `--doppler 60000` and expect a slow start.

## Where

Outdoors, or on a window sill facing open sky. Put the antenna flat with its top up, on
a metal plate if you have one (a baking tray will do). Walls and the roof take 10 to
20 dB, and the receiver needs about 37 dB-Hz.

## Record 60 seconds

With the RTL-SDR Blog drivers (`rtl-sdr-blog`, which add the `-T` bias-tee option):

```sh
rtl_sdr -f 1575420000 -s 2046000 -g 40 -T -n 122760000 gps.u8
```

- `-s 2046000`: two samples per C/A chip. The receiver needs exactly this rate.
  `rtl_sdr` prints the rate it really set; 2.046 Msps lands within 3e-8 of it.
- `-g 40`: tuner gain in dB. Anything from 30 to 49.6 works; the noise should fill tens
  of the 256 levels, not clip.
- `-T`: bias tee on. With other drivers, use `rtl_biast -b 1` first.
- `-n 122760000`: 60 s. The file is 245 MB of interleaved unsigned 8-bit I/Q.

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

Nothing found? Check the bias tee (an active antenna draws 10 to 20 mA), the sky view,
and the gain. A dongle without a TCXO needs `--doppler 60000`.

## What to expect

On the made-up signals, with the same settings, the receiver finds every satellite of
37 dB-Hz or more and fixes to about 2 m. A real sky adds what the generator leaves out:
the ionosphere (several metres, not corrected here), a troposphere (corrected with a
simple model), multipath, and a front-end filter whose correlation shape differs from
the ideal one the code-phase fit assumes (README.md, "Limits"). Expect tens of metres
until those are dealt with. No real recording has been through the receiver yet.
