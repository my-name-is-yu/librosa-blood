"""Fixtures for signal/: SciPy and soxr, run with the Python librosa environment."""
import numpy as np
import scipy.fft
import scipy.ndimage as ndi
import scipy.signal as sg
import soxr
import librosa
from fixture import save as _save


def save(name, value):
    _save("signal/" + name, np.asarray(value, dtype=complex if np.iscomplexobj(value) else float))


rng = np.random.default_rng(1)

# Windows, one row each, in the order of WINDOWS in the test file.
WINDOWS = [
    "boxcar", "triangle", "bartlett", "barthann", "parzen", "bohman", "hann", "hamming", "blackman",
    "blackmanharris", "nuttall", "flattop", "cosine", "lanczos", ("kaiser", 4.0), ("kaiser", 14.0),
    ("gaussian", 5.0), ("general_gaussian", 1.5, 4.0), ("general_hamming", 0.6),
    ("general_cosine", [0.4, 0.4, 0.2]), "tukey", ("tukey", 0.25), "exponential", ("exponential", None, 3.0),
    ("chebwin", 80), "taylor", ("taylor", 6, 45, False),
]  # fmt: skip
for n in (2, 16, 33):
    save(f"win_periodic_{n}", [sg.get_window(w, n) for w in WINDOWS])
    save(f"win_symmetric_{n}", [sg.get_window(w, n, fftbins=False) for w in WINDOWS])
save("win_kbd", sg.get_window(("kaiser_bessel_derived", 5.0), 16, fftbins=False))
# Computed afresh, because the table's flattop entries (2.776) do not match SciPy's window (3.770).
bands = [sg.get_window(k, 1000) for k in sorted(librosa.filters.WINDOW_BANDWIDTHS)]
save("win_bandwidths", [1000 * np.sum(w**2) / np.sum(w) ** 2 for w in bands])

# Filtering
x = rng.normal(size=(2, 2, 60))
save("x", x)
b, a = sg.butter(3, 0.3)
b, a = 2 * b, 2 * a
save("tf_b", b)
save("tf_a", a)
save("lfilter", sg.lfilter(b, a, x))
save("lfilter_fir", sg.lfilter([1.0, -0.97], [1.0], x))
save("lfilter_iir", sg.lfilter([1.0], [1.0, -0.97], x))
zi = sg.lfilter_zi(b, a)
save("lfilter_zi", zi)
save("lfilter_zi_short", sg.lfilter_zi([1.0, 0.5, 0.2], [1.0, -0.9]))
y, zf = sg.lfilter(b, a, x, zi=zi * x[..., :1])
save("lfilter_from_y", y)
save("lfilter_from_zi", zi * x[..., :1])
save("lfilter_from_zf", zf)
save("filtfilt", sg.filtfilt(b, a, x))
save("filtfilt_pad7", sg.filtfilt(b, a, x, padlen=7))
sos = sg.butter(5, 0.3, output="sos")
save("sos", sos)
save("sosfilt", sg.sosfilt(sos, x))
save("sosfilt_zi", sg.sosfilt_zi(sos))
zi = sg.sosfilt_zi(sos)[:, None, None, :] * x[None, ..., :1]
y, zf = sg.sosfilt(sos, x, zi=zi)
save("sosfilt_from_zi", zi)
save("sosfilt_from_y", y)
save("sosfilt_from_zf", zf)
save("sosfiltfilt", sg.sosfiltfilt(sos, x))
save("freqz", sg.freqz(b, a, worN=32)[1])
w, h = sg.freqz_sos(sos, worN=50, whole=True, fs=100)
save("freqz_sos_w", w)
save("freqz_sos_h", h)

# Every filter of librosa's semitone bank, and the other band types.
freqs, rates = librosa.filters.mr_frequencies(0.0)
save("semitone_freqs", freqs)
save("semitone_rates", rates)
save("semitone_sos", librosa.filters.semitone_filterbank(flayout="sos")[0])
save("semitone_ba", librosa.filters.semitone_filterbank(flayout="ba")[0])
for name, wp, ws, gpass, gstop in [
    ("low", 0.2, 0.3, 1, 40), ("high", 0.5, 0.35, 0.5, 60), ("wide", [0.2, 0.5], [0.1, 0.6], 2, 70),
]:  # fmt: skip
    n, wn = sg.ellipord(wp, ws, gpass, gstop)
    save(f"ellipord_{name}", [n, *np.atleast_1d(wn)])
    save(f"iirdesign_{name}_sos", sg.iirdesign(wp, ws, gpass, gstop, output="sos"))
    save(f"iirdesign_{name}_ba", sg.iirdesign(wp, ws, gpass, gstop))
for n in (1, 2, 5):
    save(f"ellip_stop_{n}", sg.ellip(n, 1, 50, [0.3, 0.6], "bandstop", output="sos"))

for family in ("butter", "cheby1", "cheby2"):
    for name, wp, ws, gpass, gstop in [
        ("low", 0.2, 0.3, 1, 40), ("high", 0.5, 0.35, 0.5, 60), ("wide", [0.2, 0.5], [0.1, 0.6], 2, 50),
        ("narrow", [0.098, 0.102], [0.096, 0.104], 1, 50),
    ]:  # fmt: skip
        z, p, k = sg.iirdesign(wp, ws, gpass, gstop, ftype=family, output="zpk")
        save(f"iirdesign_{family}_{name}_zpk", [len(z), len(p), k])
        save(f"iirdesign_{family}_{name}_sos", sg.iirdesign(wp, ws, gpass, gstop, ftype=family, output="sos"))

# Resampling
for num in (60, 30, 31, 45, 90, 101):
    save(f"resample_{num}", sg.resample(x, num, axis=-1))
save("resample_odd", sg.resample(x[..., :59], 100, axis=-1))
for up, down in ((1, 2), (2, 1), (3, 2), (160, 147), (6, 4), (2, 7)):
    save(f"resample_poly_{up}_{down}", sg.resample_poly(x, up, down, axis=-1))
# Content below 0.8 of the lowest Nyquist frequency used, faded in and out.
def band_at(t, n=700):
    tones = sum(np.cos(2 * np.pi * f * t + p) for f, p in ((0.01, 0), (0.05, 1), (0.13, 2), (0.19, 3)))
    return tones * (0.5 - 0.5 * np.cos(2 * np.pi * t / (n - 1))) ** 4 * (t <= n - 1)


band = band_at(np.arange(700))
save("band", band)
for orig, target in ((22050, 11025), (22050, 44100), (22050, 16000), (16000, 22050), (3.0, 3.7)):
    want = librosa.resample(band, orig_sr=orig, target_sr=target, res_type="soxr_vhq")
    save(f"soxr_vhq_{orig}_{target}", want)
    save(f"band_{orig}_{target}", band_at(np.arange(len(want)) * orig / target))
save("soxr_lq", librosa.resample(band, orig_sr=1, target_sr=2, res_type="soxr_lq"))
save("soxr_qq", librosa.resample(band, orig_sr=22050, target_sr=16000, res_type="soxr_qq"))

# Convolution
h = rng.normal(size=9)
save("h", h)
save("h_long", rng.normal(size=75))
hl = np.load("fixtures/signal/h_long.npy")
for mode in ("full", "same", "valid"):
    save(f"convolve_{mode}", sg.convolve(x, h[None, None], mode=mode))
    save(f"convolve_even_{mode}", sg.convolve(x, h[None, None, :8], mode=mode))
save("convolve_long_full", sg.convolve(x[0, 0], hl))
save("convolve_long_same", sg.convolve(x[0, 0], hl, mode="same"))
save("convolve_long_valid", sg.convolve(x[0, 0], hl, mode="valid"))

# Savitzky-Golay
m = rng.normal(size=(2, 11, 13))
save("m", m)
for order in (1, 2):
    for axis in (-1, -2):
        save(f"delta_{order}_{axis}", librosa.feature.delta(m, order=order, axis=axis))
for mode in ("mirror", "constant", "nearest", "wrap"):
    save(f"delta_{mode}", librosa.feature.delta(m, mode=mode, width=7, cval=1.5))
save("savgol", sg.savgol_filter(m, 11, 5, deriv=2, delta=0.5))
save("savgol_even", sg.savgol_filter(m, 6, 3))

# Waveforms
s = np.arange(150) / 50
save("chirp_linear", sg.chirp(s, 2, 3, 20, method="linear", phi=-90))
save("chirp_log", sg.chirp(s, 2, 3, 20, method="logarithmic", phi=30))
save("chirp_flat", sg.chirp(s, 5, 3, 5, method="logarithmic"))
u = np.linspace(-10, 10, 101)
save("saw_t", u)
save("sawtooth", [sg.sawtooth(u), sg.sawtooth(u, 0.5), sg.sawtooth(u, 0.0)])
save("square", [sg.square(u), sg.square(u, 0.3)])

# DCT
for kind in (1, 2, 3, 4):
    for norm in (None, "ortho", "forward"):
        for inv, f in (("dct", scipy.fft.dct), ("idct", scipy.fft.idct)):
            save(f"{inv}_{kind}_{norm}", f(m, type=kind, norm=norm))
save("dct_rows", scipy.fft.dct(m, type=2, norm="ortho", axis=-2))
save("idct_padded", scipy.fft.idct(m, type=2, norm="ortho", axis=-2, n=20))
save("dct_cropped", scipy.fft.dct(m, type=3, n=8))

# ndimage
g = rng.integers(0, 12, size=(14, 11)).astype(float)
save("g", g)
for size in (1, 5, 6, 31):
    save(f"median_cols_{size}", ndi.median_filter(g, size=(1, size), mode="reflect"))
    save(f"median_rows_{size}", ndi.median_filter(g, size=(size, 1), mode="reflect"))
for mode in ("reflect", "mirror", "nearest", "wrap", "constant"):
    kw = dict(mode=mode, cval=3.5)
    for name, f in (("max", ndi.maximum_filter1d), ("min", ndi.minimum_filter1d), ("mean", ndi.uniform_filter1d)):
        save(f"{name}_{mode}", f(g, 6, axis=-2, origin=-3, **kw))
        save(f"{name}_{mode}_long", f(g, 50, axis=-1, **kw))
    save(f"percentile_{mode}", ndi.percentile_filter(g, 30, size=(1, 7), origin=(0, 2), **kw))
    save(f"convolve1d_{mode}", ndi.convolve1d(g, h[:6], origin=1, **kw))
    save(f"ndconvolve_{mode}", ndi.convolve(g, h[:6].reshape(2, 3), **kw))
save("percentile_100", ndi.percentile_filter(g, 100, size=(1, 7)))
save("ndconvolve_big", ndi.convolve(m, np.resize(h, (1, 30, 5))))
save("ndconvolve_even", ndi.convolve(g, np.resize(h, (4, 4))))
save("ndconvolve_cens", ndi.convolve(m, h[None, None], mode="constant"))
gaps = g.copy()
gaps[3, 4], gaps[9, 7] = np.nan, np.inf
save("ndconvolve_ignored", ndi.convolve(gaps, [[0, 1.5, np.nan], [1e-17, 0, 2], [0, 0, 0]]))
for n, angle in ((9, 20.0), (10, -13.5), (7, 45.0), (6, 90.0)):
    k = np.diag(sg.get_window("hann", n, fftbins=False)) + 0.01 * g[:n, :n]
    save(f"rotate_in_{n}", k)
    save(f"rotate_{n}", ndi.rotate(k, angle, order=5, prefilter=False))
# Angles that put points right on the edge of the input, where rounding decides if they count.
for i, (shape, angle) in enumerate([((4, 8), 30), ((1, 8), 405), ((1, 10), 135), ((7, 1), 405), ((11, 2), 120)]):
    save(f"rotate_edge_{i}", ndi.rotate(g.ravel()[: np.prod(shape)].reshape(shape), angle, order=5, prefilter=False))
peaks = np.zeros_like(g)
peaks[sg.argrelmax(g, axis=0)] = 1
save("argrelmax", peaks)
