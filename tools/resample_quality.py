"""Compares the windowed-sinc modes of librosa.resample with an ideal resampler, next to soxr behind Python librosa.

    python tools/resample_quality.py [MODE ...]

Needs soxr and `blood` on the PATH. For tones in the passband, prints the largest difference from the exact tone. For tones
above the new Nyquist frequency, prints the largest sample that is left. Both are in dB below the tone. Exits with 1 if this
library is worse than soxr anywhere. tests/resample_tests.blood holds it to limits taken from here.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import soxr

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# How much of the band below the lower Nyquist frequency soxr promises to keep.
EDGES = {"soxr_hq": 0.9136, "soxr_vhq": 0.9115, "soxr_mq": 0.9151, "soxr_lq": 0.6763}
RATES = [(22050, 11025), (22050, 44100), (22050, 16000), (22050, 20811.3), (48000, 44100), (44100, 48000), (44100, 8000),
         (16000, 24000), (48000, 16000), (44100, 11111.1), (44100, 35000), (22050, 8820.7), (8000, 40000),
         (44100, 2205), (44100, 1323.7), (192000, 4000), (1, 2**0.5)]
TONES = 48

PACKAGE = """/// Resamples files for resample_quality.py.
Package {
    name: "quality"
    entry: "quality.main"
    caps: [.Fs, .Env]
    deps: [Dep { name: "librosa", caps: [.Fs] }]
}
"""
MAIN = """namespace quality

/// Arguments: input file, output file, two rates and a mode.
pub fn main() needs { std.sys.Fs, std.sys.Env } fails { std.sys.IoError, std.Malformed, librosa.Error } {
    let args = std.os.args()
    let y = librosa.npy.load(args[0])?
    let kind: librosa.ResampleType = match args[4] { "soxr_vhq" => .SoxrVhq, "soxr_mq" => .SoxrMq, "soxr_lq" => .SoxrLq, _ => .SoxrHq }
    let rates = (std.num.parse_f64(args[2])?, std.num.parse_f64(args[3])?)
    let out = librosa.resample(y, .{ orig_sr: rates.0, target_sr: rates.1, res_type: kind })?
    std.sys.Fs.write(args[1], librosa.npy.encode(out))?
}
"""


def main():
    modes = sys.argv[1:] or list(EDGES)
    worse = False
    # The workspace takes in every folder there, which lets the program find the library.
    with tempfile.TemporaryDirectory(prefix="quality_", dir=os.path.join(ROOT, "examples")) as tmp:
        for name, text in (("package.blood", PACKAGE), ("main.blood", MAIN)):
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        exe, source, result = (os.path.join(tmp, name) for name in ("quality", "in.npy", "out.npy"))
        subprocess.run(["blood", "build", "quality.main", "-o", exe], cwd=tmp, check=True, stdout=sys.stderr)

        def ours(x, a, b, mode):
            np.save(source, x)
            subprocess.run([exe, source, result, repr(float(a)), repr(float(b)), mode], check=True)
            return np.load(result)

        def theirs(dtype):
            return lambda x, a, b, mode: soxr.resample(x.T.astype(dtype), a, b, quality=mode).T.astype(float)

        ways = [ours, theirs(np.float32), theirs(np.float64)]
        phase = np.random.default_rng(0).uniform(0, 2 * np.pi, (TONES, 1))
        tone = lambda f, t: np.cos(2 * np.pi * f[:, None] * t + phase)
        print(f"{'':32}{'passband':^27}{'stopband':^27}\n{'':32}" + f"{'ours':>9}{'float32':>9}{'float64':>9}" * 2)
        for mode in modes:
            for a, b in RATES:
                nyquist = 0.5 * min(1, b / a)
                # Long enough for the filters, which grow with the ratio.
                length = int(max(30000, 1500 * a / b))
                line = []
                for low, high, gain in ((0.001, 0.999 * nyquist * EDGES[mode], 1), (1.0005 * nyquist, 0.499, 0)):
                    if low >= high:
                        continue
                    f = np.linspace(low, high, TONES)
                    for way in ways:
                        y = way(tone(f, np.arange(length)), a, b, mode)
                        # The ends ring, since the tone starts and stops there.
                        cut = slice(y.shape[1] // 5, -(y.shape[1] // 5))
                        rest = y - gain * tone(f, np.arange(y.shape[1]) * a / b)
                        line.append(20 * np.log10(np.abs(rest[:, cut]).max()))
                    worse |= line[-3] > min(line[-2:])
                print(f"{mode:9}{a:>9} to {b:<9}  " + "".join(f"{v:9.1f}" for v in line), flush=True)
    sys.exit(int(worse))


if __name__ == "__main__":
    main()
