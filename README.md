# librosa for Blood

A port of the Python audio and music analysis library [librosa](https://github.com/librosa/librosa)
1.1.0 to the [Blood](https://github.com/anomalyco/blood) programming language. It is written entirely
in Blood, including the work librosa leaves to NumPy, SciPy, scikit-learn and soxr: Fourier
transforms, linear algebra, IIR filter design and resampling.

> Blood is a pre-alpha language. This package is tested with Blood 0.0.22 and may need changes for
> later versions.

This is an unofficial port and is not affiliated with the librosa project.

![Log-frequency power spectrogram drawn by librosa.display](docs/images/spectrogram.svg)

## Installation

Add the package to a Blood project with the full SHA of a commit from this repository:

```sh
blood pkg add github:my-name-is-yu/librosa-blood@COMMIT_SHA --name librosa --caps Fs
blood pkg lock
```

## Usage

```rust
let (y, sr) = librosa.load("song.flac")?
let beats = librosa.beat.beat_track(.Audio(y), .{ sr })?
let mfcc = librosa.feature.mfcc(.Audio(y), .{ n_mfcc: 13, mel: .{ sr } })?
let spec = librosa.stft(y, .{ n_fft: 1024 })?
```

Functions keep their Python names and defaults. Keyword arguments go in one options struct, `.{ .. }`,
passed last. Where Python takes either `y=` or `S=`, write `.Audio(y)` or `.Spectrogram(s)`.
Functions that can fail return a `librosa.Error`.

[`examples/analyze`](examples/analyze/main.blood) is a complete program that analyses a file, and
[`examples/display`](examples/display/main.blood) draws the figures in `docs/images`:

```sh
blood build analyze.main -o analyze
./analyze song.wav
```

## What is included

| Namespace | Contents |
|---|---|
| `librosa` | Audio I/O, resampling, STFT, CQT/VQT, Griffin-Lim, YIN/pYIN, decibel, note and frequency conversion |
| `librosa.feature` | Mel spectrograms, MFCC, chroma, spectral features, tempograms, feature inversion |
| `librosa.onset`, `librosa.beat` | Onset detection, beat tracking, PLP |
| `librosa.decompose`, `librosa.effects` | NMF, HPSS, time stretching, pitch shifting, silence trimming |
| `librosa.segment`, `librosa.sequence` | Recurrence matrices, clustering, DTW, RQA, Viterbi decoding |
| `librosa.filters`, `librosa.util` | Filter banks, framing, normalization, peak picking |
| `librosa.display` | Spectrograms, waveforms and other figures as SVG, with librosa's axes and tick labels |
| `librosa.signal`, `librosa.linalg`, `librosa.fft` | The SciPy and NumPy routines the rest relies on |

## Differences from Python

- All computation uses `f64`. Python often uses `float32`, so the last digits differ.
- The `soxr_*` resamplers are an independent implementation. They closely match soxr for signals
  within the passband, but differ near abrupt starts and ends.
- Functions that use random numbers, such as Griffin-Lim and some NMF initialisations, give other
  values than Python for the same seed.
- `load` reads WAV and FLAC. MP3 and OGG fail with `Error.Unsupported`.
- Example downloads (`ex`, `example`, `loadx`), `cite` and the threaded `StreamBridge` are not included.
- `librosa.display` draws its own SVG figures instead of using matplotlib, so layouts differ.
- Convert note names to frequencies first, for example with `librosa.note_to_hz("C2")?`.

Doc comments describe smaller differences function by function.

## Performance

`bench/compare.py` times 101 functions against Python librosa on 30 seconds of audio at 22050 Hz, one
thread each. This library always computes in `f64`; Python is given `float32` with `--float32`, and
`float64` otherwise.

```sh
python bench/compare.py --float32
python bench/compare.py stft
```

Against Python with `float32` input on an x86-64 cloud machine, with Blood 0.0.22, 97 of the 101 are
faster by median time. The exceptions:

| Function | Speed relative to `float32` Python | Reason |
|---|---|---|
| `abs` of a spectrogram | about 0.45x | Limited by memory traffic, and `f64` moves twice the data |
| `decompose` with 8 components, NMF of a pitch spectrogram | about equal | Python's matrix library uses 512-bit instructions |
| `resample` with `res_type` `fft` | level to 1.35x; 0.3x to 0.7x for many lengths | Only some pairs of lengths have a fast path |

Some others, such as `power_to_db`, `resample_fractional` and `stft_400`, lead by only 10 to 30%, and
single runs on a busy machine can go either way. The default resampler, `soxr_hq`, is faster than
Python in all the ratios timed.

## Development

```sh
blood check
blood test --all-reaching
blood lint
```

The tests compare results with the output of the Python library, stored in `fixtures/`. To regenerate
it, run `python tools/fixtures_<area>.py` in an environment with librosa 1.1.0. [PORTING.md](PORTING.md)
describes the porting rules.

## License

librosa is distributed under the ISC license; see [LICENSE-librosa.md](LICENSE-librosa.md).
