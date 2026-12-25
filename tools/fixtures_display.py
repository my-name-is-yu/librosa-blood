"""Fixtures for display/. Needs matplotlib on PYTHONPATH.

Text goes to .txt files, one case per line with tab-separated fields; lists are joined by "|", and "!" stands
for a call that raises.
"""
import os
import warnings

import librosa
import librosa.display as D
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as T
import numpy as np
from librosa.display import formatting as F
from librosa.display import image as I
from librosa.display import multi as M
from librosa.display import signal as S

from fixture import ROOT, save

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)


def table(name, rows):
    path = os.path.join(ROOT, "display", name + ".txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write("\t".join(cell(x) for x in row) + "\n")


def cell(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return "|".join(cell(v) for v in x)
    if isinstance(x, (bool, np.bool_)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return repr(float(x))
    return "-" if x is None else str(x)


def attempt(f):
    try:
        return f()
    except Exception:
        return "!"


def num(name, value):
    save("display/" + name, np.asarray(value))


class View:
    """Stands in for an axis: a fixed view, data range and room for tick labels."""

    def __init__(self, vmin, vmax, dmax=1.0, space=9, minpos=np.inf):
        self.v, self.d, self.space, self.minpos = (vmin, vmax), (0.0, dmax), space, minpos

    def get_view_interval(self):
        return self.v

    def get_data_interval(self):
        return self.d

    def get_tick_space(self):
        return self.space

    def get_minpos(self):
        return self.minpos


# Number formats
xs = np.concatenate([
    [0.0, 1.0, -1.0, 0.1, 100.0, 123456.0, 1234567.0, 999999.5, 999999.4, 0.0001, 0.00001234, 0.5, 2.5, 1e100, 1e-100],
    10.0 ** rng.uniform(-7, 8, 30) * rng.choice([-1, 1], 30),
])
table("general", [(x, p, f"{x:.{p}g}") for x in xs for p in (1, 2, 3, 6)])

# Formatters: name, options, view, position, label
rows = []
times = [0.0, 0.0005, 0.35, 1.0, 1.25, 9.96, 59.99, 60.0, 61.5, 90.0, 119.0, 3599.0, 3600.0, 3725.0, 7322.2, -3.5]
for unit in (None, "h", "m", "s", "ms"):
    for lag in (False, True):
        for vmax, dmax in ((0.5, 0.5), (30.0, 40.0), (100.0, 120.0), (8000.0, 7000.0)):
            f = F.TimeFormatter(lag=lag, unit=unit)
            f.set_axis(View(0.0, vmax, dmax))
            for x in times:
                rows.append(("time", [unit, lag], 0.0, vmax, dmax, x, attempt(lambda: f(x))))
views = [(20.0, 11025.0), (400.0, 1000.0), (440.0, 700.0), (900.0, 300.0), (0.0, 1.5)]
hz = [-1.0, 0.0, 0.7, 27.5, 261.63, 440.0, 452.0, 466.0, 987.6, 1000.0, 1500.0, 12345.678, 1e6]


def adaptive(kind, options, make):
    for lo, hi in views:
        for major in (True, False):
            f = make(major)
            f.set_axis(View(lo, hi))
            for x in hz:
                rows.append((kind, [major, *options], lo, hi, 1.0, x, attempt(lambda: f(x))))


for key, uni, octave in (("C:maj", True, True), ("Eb:min", True, True), ("F#:maj", False, False)):
    adaptive("note", [key, uni, octave], lambda m: F.NoteFormatter(key=key, unicode=uni, octave=octave, major=m))
for Sa, mela, abbr, uni in ((261.63, None, False, True), (200.0, 22, True, True), (240.0, "kanakangi", False, False)):
    adaptive("svara", [Sa, mela, abbr, uni], lambda m: F.SvaraFormatter(Sa=Sa, mela=mela, abbr=abbr, unicode=uni, major=m))
for intervals, unison, uni in (("ji5", None, True), ("pythagorean", "D", False)):
    adaptive("fjs", [intervals, unison, uni], lambda m: F.FJSFormatter(
        fmin=65.4, n_bins=60, bins_per_octave=12, intervals=intervals, unison=unison, unicode=uni, major=m))
adaptive("loghz", [], lambda m: F.LogHzFormatter(major=m))
adaptive("eng", [], lambda m: F.AdaptiveEngFormatter(major=m, unit="Hz"))
eng = F.AdaptiveEngFormatter()
eng.set_axis(View(1e-9, 1e12))
for x in (1e-40, 3e-6, 0.02, 999.9996, 999999.6, 5e12, 1e33, 1e36):
    rows.append(("engmajor", [], 1e-9, 1e12, 1.0, x, eng(x)))


def simple(kind, options, make, at):
    f = make()
    for x in at:
        rows.append((kind, options, 0.0, 1.0, 1.0, x, attempt(lambda: f(x))))


bins = [0.0, 1.0, 5.0, 6.7, 11.0, 12.0, 23.0]
for key, uni in (("C:maj", True), ("Bb:min", False)):
    simple("chroma", [key, uni], lambda: F.ChromaFormatter(key=key, unicode=uni), bins)
    for base in ("C", "Eb"):
        simple("fifths", [key, uni, base], lambda: F.ChromaFifthsFormatter(key=key, unicode=uni, fifths_base=base), bins)
for Sa, mela, abbr, uni in ((None, None, True, True), (3, 5, False, True), (7, "kanakangi", True, False)):
    simple("chromasvara", [Sa, mela, abbr, uni], lambda: F.ChromaSvaraFormatter(Sa=Sa, mela=mela, abbr=abbr, unicode=uni), bins)
for intervals, n, unison, uni in (("ji3", 12, "C", True), ("pythagorean", 17, "F", False)):
    simple("chromafjs", [intervals, n, unison, uni], lambda: F.ChromaFJSFormatter(
        intervals=intervals, bins_per_octave=n, unison=unison, unicode=uni), bins)
simple("tonnetz", [], F.TonnetzFormatter, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, -1.0, 6.0, -7.0])
simple("radians", [], lambda: lambda x: F._radian_formatter(x, None), [k * np.pi / 4 for k in range(-8, 9)] + [np.pi / 3, 2.5, -7 * np.pi / 16, 0.01])
simple("db", [], lambda: lambda x: "% -3.f" % x, [0.0, -0.4, 5.0, -5.0, -80.0, 12.0, 100.0, 2.5])
table("format", rows)

# Locators in random views
rows = []
for i in range(40):
    space = int(rng.integers(1, 14))
    a = float(rng.uniform(-100, 100) * 10.0 ** rng.integers(-6, 7))
    w = float(rng.uniform(0.1, 100) * 10.0 ** rng.integers(-6, 5))
    if i % 7 == 0:
        a = 0.0
    if i % 11 == 3:
        a, w = abs(a) * 1e4, w * 1e-3
    lo, hi = (a, a + w) if i % 5 else (a + w, a)
    for kind, loc in (("auto", T.AutoLocator()), ("time", T.MaxNLocator(prune=None, steps=[1, 1.5, 5, 6, 10]))):
        loc.set_axis(View(lo, hi, 1.0, space))
        loc.create_dummy_axis = lambda **k: None
        rows.append((kind, lo, hi, space, loc.tick_values(lo, hi)))
semitones = 2.0 ** (np.arange(1, 12) / 12.0)
for i in range(40):
    space = int(rng.integers(1, 14))
    lo = float(2.0 ** rng.uniform(0, 12))
    hi = lo * float(2.0 ** rng.uniform(0.1, 14 if i % 2 else 3))
    for kind, subs in (("log1", (1.0,)), ("logoffset", (1.03,)), ("logminor", semitones)):
        loc = T.LogLocator(base=2.0, subs=subs)
        loc.set_axis(View(lo, hi, 1.0, space, lo))
        rows.append((kind, lo, hi, space, loc.tick_values(lo, hi)))
for lo, hi in ((0.0, 11025.0), (-500.0, 4000.0), (-9000.0, -3000.0), (-20.0, 5.0), (1.0, 50.0), (0.0, 30.0), (300.0, 9000.0), (0.0, 1e9)):
    for kind, subs in (("symlog1", (1.0,)), ("symlogminor", semitones)):
        loc = T.SymmetricalLogLocator(base=2.0, linthresh=64.0, subs=subs)
        rows.append((kind, lo, hi, 9, loc.tick_values(lo, hi)))
table("locate", rows)

# Plain number labels, for ticks that a locator chose and for odd ones
rows = []
for i in range(80):
    a = float(rng.uniform(-100, 100) * 10.0 ** rng.integers(-7, 8))
    w = float(rng.uniform(0.1, 100) * 10.0 ** rng.integers(-7, 6))
    if i % 4 == 0:
        a, w = abs(a) * 1e3, w * 1e-3
    if i % 9 == 0:
        a = 0.0
    f = T.ScalarFormatter(useOffset=True)
    view = View(a, a + w)
    f.set_axis(view)
    ticks = T.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(a, a + w)
    if i % 10 == 9:
        ticks = ticks[1:2]
    labels = f.format_ticks(ticks)
    rows.append((a, a + w, ticks, labels, T.ScalarFormatter.fix_minus(f.get_offset())))
table("scalar", rows)

# Whole axes, as specshow sets them up
OPTIONS = {
    "default": {},
    "key": dict(key="Eb:maj"),
    "plain": dict(key="F#:min", unicode=False),
    "fmin": dict(fmin=librosa.note_to_hz("E2")),
    "ji": dict(intervals="ji5", fmin=librosa.note_to_hz("C2"), unison="C"),
    "py": dict(intervals="pythagorean", fmin=librosa.note_to_hz("A1"), bins_per_octave=24),
    "ratios": dict(intervals=[1.0, 9 / 8, 5 / 4, 4 / 3, 3 / 2, 5 / 3, 15 / 8], fmin=55.0, bins_per_octave=7),
    "equal": dict(intervals="equal", fmin=librosa.note_to_hz("C2"), tuning=0.25, bins_per_octave=24),
    "sa": dict(Sa=librosa.note_to_hz("D4")),
    "mela": dict(Sa=librosa.note_to_hz("G3"), mela=22),
    "chromasa": dict(Sa=5, thaat="bhairav"),
    "chromamela": dict(Sa=2, mela="kanakangi"),
    "base": dict(fifths_base="F"),
    "rate": dict(sr=8000, hop_length=100),
    "windows": dict(n_fft=255, win_length=200),
    "mel": dict(fmin=30.0, fmax=8000.0, htk=True),
    "tempo": dict(tempo_min=30, tempo_max=200),
}
CASES = [
    ("off", "default", 9), ("linear", "default", 1025), ("hz", "rate", 129), ("fft", "windows", 128), ("fft_note", "default", 1025),
    ("fft_note", "key", 129), ("fft_svara", "sa", 1025), ("fft_svara", "mela", 257), ("log", "default", 1025), ("log", "rate", 65),
    ("oct3", "default", 1025), ("log_oct3", "default", 1025), ("mel", "default", 128), ("mel", "mel", 40), ("mel_oct3", "default", 128),
    ("cqt_hz", "default", 84), ("cqt_hz", "fmin", 24), ("cqt_note", "default", 84), ("cqt_note", "key", 18), ("cqt_note", "plain", 30),
    ("cqt_note", "fmin", 11), ("cqt_svara", "sa", 84), ("cqt_svara", "mela", 20), ("cqt_oct3", "default", 84), ("cqt_oct3", "default", 20),
    ("logfreq_hz", "default", 50), ("logfreq_note", "default", 50), ("logfreq_svara", "sa", 50), ("logfreq_oct3", "default", 50),
    ("vqt_hz", "ji", 60), ("vqt_note", "ji", 60), ("vqt_note", "py", 40), ("vqt_fjs", "ji", 60), ("vqt_fjs", "py", 40), ("vqt_fjs", "ratios", 14),
    ("vqt_oct3", "ji", 60), ("vqt_hz", "default", 12), ("pitch_hz", "default", 60), ("pitch_hz", "ji", 60), ("pitch_note", "equal", 48),
    ("pitch_note", "ji", 20), ("pitch_svara", "sa", 60), ("pitch_svara", "ji", 60), ("pitch_oct3", "equal", 60), ("pitch_fjs", "ji", 24),
    ("chroma", "default", 12), ("chroma", "key", 24), ("chroma_fifths", "default", 12), ("chroma_fifths", "base", 12),
    ("chroma_h", "default", 12), ("chroma_h", "chromasa", 12), ("chroma_c", "chromamela", 12), ("chroma_c", "default", 12),
    ("chroma_fjs", "ji", 12), ("chroma_fjs", "ratios", 7), ("chroma_fjs", "py", 24), ("tonnetz", "default", 6), ("frames", "default", 200),
    ("time", "default", 20), ("time", "default", 400), ("time", "default", 5000), ("time", "default", 200000), ("h", "default", 300000), ("m", "default", 9000),
    ("s", "rate", 700), ("ms", "default", 30), ("lag", "default", 400), ("lag_h", "default", 200000), ("lag_m", "default", 9000),
    ("lag_s", "default", 400), ("lag_ms", "default", 30), ("tempo", "default", 384), ("tempo", "tempo", 384),
    ("fourier_tempo", "default", 193), ("fourier_tempo", "windows", 101), ("cqt_svara", "default", 84),
]
rows = []


def shown(axis, minor):
    lo, hi = sorted(axis.get_view_interval())
    tr = axis.get_transform()
    a, b = tr.transform([lo, hi])
    ticks = axis.get_minorticklocs() if minor else axis.get_majorticklocs()
    labels = (axis.get_minor_formatter() if minor else axis.get_major_formatter()).format_ticks(ticks)
    keep = [i for i, t in enumerate(ticks) if a - 1e-10 * (b - a) <= tr.transform([t])[0] <= b + 1e-10 * (b - a)]
    return [float(ticks[i]) for i in keep], [labels[i].replace("|", "") for i in keep]


for kind, name, n in CASES:
    options = OPTIONS[name]
    coords = attempt(lambda: I._mesh_coords(kind, None, n, **{**dict(sr=22050, hop_length=512, bins_per_octave=12, tuning=0.0), **options}))
    for which, size in (("y", 4.8), ("y", 1.2), ("x", 6.4)):
        fig, ax = plt.subplots(figsize=(size, 4.0) if which == "x" else (4.0, size))
        data = np.zeros((n, 3) if which == "y" else (3, n))
        try:
            D.specshow(data, ax=ax, **{which + "_axis": kind}, **options)
        except Exception:
            rows.append((kind, name, n, which, "!"))
            plt.close(fig)
            continue
        fig.canvas.draw()
        axis = ax.yaxis if which == "y" else ax.xaxis
        space = axis.get_tick_space()
        major, minor = shown(axis, False), shown(axis, True)
        rows.append((kind, name, n, which, space, *axis.get_view_interval(), axis.get_label_text(), *major, *minor))
        plt.close(fig)
    if not isinstance(coords, str) and n <= 200:
        num(f"coords_{kind}_{name}_{n}", coords)
table("axes", rows)

# Colormaps, normalisation and the colours of whole images
for name in ("magma", "coolwarm", "twilight_shifted", "gray", "gray_r"):
    cmap = matplotlib.colormaps[name]
    num("cmap_" + name, cmap(np.arange(cmap.N), bytes=True)[:, :3].astype(np.uint8))
data = {
    "positive": np.abs(rng.normal(size=(5, 4))),
    "both": rng.normal(size=(5, 4)) + 0.3,
    "negative": -np.abs(rng.normal(size=(5, 4))),
    "outlier": np.where(np.arange(400).reshape(20, 20) == 7, -5.0, np.linspace(0.1, 3, 400).reshape(20, 20)),
    "flags": rng.integers(0, 2, (5, 4)).astype(bool),
    "constant": np.full((5, 4), 2.0),
    "holes": np.where(np.arange(20).reshape(5, 4) % 7 == 3, np.nan, rng.normal(size=(5, 4)) + 3),
    "spectrum": rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4)),
}
for name, d in data.items():
    num("data_" + name, d.astype(np.float64) if d.dtype == bool else d)
rows = []
for name in ("positive", "both", "negative", "outlier", "flags", "constant", "holes"):
    for robust in (True, False):
        for thresh in (0.0, 1.0, -0.5):
            rows.append((name, robust, thresh, D.infer_cmap(data[name], robust=robust, div_thresh=thresh).name))
rows.append(("spectrum", True, 0.0, attempt(lambda: D.infer_cmap(data["spectrum"]))))
table("infer", rows)
SHOW = {
    "plain": {}, "limits": dict(vmin=-1.0, vmax=2.0), "thresh": dict(div_thresh=0.5), "db": dict(vscale="dB"), "dbfs": dict(vscale="dBFS", top_db=20),
    "dbpower": dict(vscale="dB[power,0.5]"), "phase": dict(vscale="phase"), "dphase": dict(vscale="dphase", x_axis="time", y_axis="fft", n_fft=8),
    "dphase_t": dict(vscale="dphase_t", x_axis="chroma", y_axis="time"), "fifths": dict(y_axis="chroma_fifths", fifths_base="G"),
}
for name, show in [(n, "plain") for n in data] + [("both", "limits"), ("both", "thresh"), ("positive", "db"), ("spectrum", "db"), ("spectrum", "dbfs"),
                   ("spectrum", "dbpower"), ("spectrum", "phase"), ("spectrum", "dphase"), ("spectrum", "dphase_t"), ("both", "phase"), ("twelve", "fifths")]:
    d = data[name] if name in data else rng.normal(size=(12, 5))
    if name not in data:
        num("data_" + name, d)
    fig, ax = plt.subplots()
    img = D.specshow(d, ax=ax, **SHOW[show])
    v = img.get_array()
    num(f"rgba_{name}_{show}", img.to_rgba(v, bytes=True).astype(np.uint8))
    if show != "plain":
        num(f"values_{name}_{show}", np.ma.filled(v, np.nan).astype(np.float64))
    plt.close(fig)
texts = ["dB", "dBFS", "dB[0.1]", "dB[power]", "dB[power,0.1]", "dBFS[power]", "dBFS[1.0]", "dBFS[power,2]", "phase", "dphase", "dphase_t", "db", "dB[]",
         "dB[foo]", "dB[power,]", "dB[power0.1]", "dB[-1e-3]", "dB[1.]", "dB[.5]", "dB[+2]", "dB[1e]", "dB[ 1]", "dB[1][2]", "dB[power,power]", "", "dBx", "dB[nan]", "dB[inf]"]
table("vscale", [(t, attempt(lambda: I._parse_vscale(t)) if t.startswith("dB") else ("ok" if t in ("phase", "dphase", "dphase_t") else "!")) for t in texts])

# Waveforms
y = np.stack([rng.normal(size=1003) * np.hanning(1003), rng.uniform(-1, 1, 1003)])
num("wave", y)
for points in (100, 300, 5000):
    hop = max(1, y.shape[-1] // points)
    num(f"envelope_{points}", S._envelope(y, hop))
rows = []
for points in (200, 5000):
    for offset in (0.0, 1.0):
        for lo, hi in ((0.0, 1.003), (0.3, 0.45), (0.9, 1.2), (-1.0, 0.1), (1.4, 1.55), (5.0, 6.0), (1.0, 1.15), (0.0, 0.05), (1.9, 2.1)):
            fig, ax = plt.subplots()
            w = D.waveshow(y[0], sr=1000, max_points=points, offset=offset, ax=ax)
            ax.set_xlim(lo, hi)
            if w.steps.get_visible():
                t = np.asarray(w.steps.get_xdata())
                first = int(round((t[0] - offset) * 1000))
                rows.append((points, offset, lo, hi, [first, first + len(t)]))
            else:
                rows.append((points, offset, lo, hi, "envelope"))
            plt.close(fig)
table("window", rows)
for i, options in enumerate((dict(), dict(n_bars=30, gap_ratio=0.1, rounding_ratio=0.2, offset=2.0), dict(n_bars=2000, rounding_ratio=0))):
    fig, ax = plt.subplots()
    patches = []
    keep = S.mcollections.PatchCollection
    S.mcollections.PatchCollection = lambda p, **k: (patches.extend(p), keep(p, **k))[1]
    D.wavebars(y, sr=1000, ax=ax, **options)
    S.mcollections.PatchCollection = keep
    num(f"bars_{i}", [[p.get_x(), p.get_y(), p.get_y() + p.get_height(), p.get_width(), p.get_boxstyle().rounding_size] for p in patches])
    num(f"bars_limits_{i}", [*ax.get_xlim(), *ax.get_ylim()])
    plt.close(fig)

f0 = np.where(np.arange(20) % 6 == 5, np.nan, 220.0 * 2.0 ** rng.uniform(0, 2, 20))
num("f0", f0)
t = np.concatenate([[-0.1, 0.5, 0.75, 0.7499, 2.0], np.sort(rng.uniform(0.4, 1.5, 30))])
a = rng.uniform(-1, 1, 35)
f = F.Transformf0(f0, sr=1000, hop_length=50, bins_per_octave=24, norm=0.5, offset=0.5)
num("f0_times", t)
num("f0_samples", a)
out = f.transform(np.column_stack([t, a]))
num("f0_applied", out[:, 1])
num("f0_inverted", f.inverted().transform(np.column_stack([t, 200.0 + 100 * a]))[:, 1])

# Limits of other plots: waves around f0, loops, lines
rows = []
for name, draw in {
    "wave": lambda ax: D.waveshow(y[0], sr=1000, ax=ax),
    "wavesparse": lambda ax: D.waveshow(y, sr=1000, max_points=100, offset=1.0, ax=ax),
    "wavetransposed": lambda ax: D.waveshow(y[0], sr=1000, transpose=True, ax=ax),
    "wavef0": lambda ax: D.wavef0(y[0], f0=f0, sr=1000, hop_length=50, ax=ax, max_points=100),
    "wavef0bars": lambda ax: D.wavef0(y[0], f0=f0, sr=1000, hop_length=50, ax=ax, method="wavebars", transpose=True),
    "line": lambda ax: ax.plot([1.0, 3.0, 2.0], [5.0, np.nan, 7.0]),
    "flat": lambda ax: ax.plot([1.0, 3.0], [5.0, 5.0]),
    "linelog": lambda ax: (ax.set_yscale("log", base=2), ax.plot([1.0, 3.0, 2.0], [5.0, 80.0, 0.0])),
    "overlay": lambda ax: (D.specshow(np.zeros((84, 40)), y_axis="cqt_note", x_axis="time", ax=ax), ax.plot([0.1, 0.5], [40.0, 9000.0])),
    "empty": lambda ax: None,
}.items():
    fig, ax = plt.subplots()
    draw(ax)
    rows.append((name, *ax.get_xlim(), *ax.get_ylim()))
    plt.close(fig)
table("limits", rows)

# Loop locator: period, divisions, view, ticks
rows = []
for period in (1.0, 6.0, 7.3):
    for divisions, nbins in ((None, 8), (None, 5), (None, 100), (5, 8), ([0.0, 0.5, 2.75], 8), ([], 8), (0, 8), ([np.inf], 8)):
        loc = attempt(lambda: F._LoopLocator(period, divisions=divisions, nbins=nbins))
        for lo, hi in ((0.0, period), (0.0, 2 * period), (-1.0, 4.0), (3.0, 1.0), (0.1, period + 0.1), (np.nan, 1.0)):
            out = "!" if loc == "!" else loc.tick_values(lo, hi)
            rows.append((period, "list" if isinstance(divisions, list) else divisions, divisions if isinstance(divisions, list) else nbins, lo, hi, out))
table("loop", rows)

# Colour groups of a multiplot, and outline colours
rows = []
for name, share in (("never", None), ("all", True), ("row", "row"), ("col", "col"), ("groups", [3, 1, 3, 2, 1, 1]), ("bad", [1, 2])):
    groups = attempt(lambda: M._mp_setup_prop_group(share, (2, 3)))
    rows.append((name, "!" if isinstance(groups, str) else [matplotlib.colors.to_hex(p["color"]) for p in M._mp_setup_properties(groups, [], None).ravel()]))
table("groups", rows)
rows = []
for name in ("positive", "both", "negative", "outlier", "constant", "holes", "none", "dark"):
    fig, ax = plt.subplots()
    if name in data:
        D.specshow(data[name], ax=ax)
    if name == "dark":
        ax.set_facecolor("#303030")
    rows.append((name, M._get_ax_bright_highlight(ax)))
    plt.close(fig)
table("highlight", rows)
