"""Fixtures for core/constantq: run with the Python librosa environment."""
import warnings
import numpy as np
import librosa
from fixture import save as _save

warnings.simplefilter("ignore")

def save(name, value):
    _save("cqt/" + name, value)

rng = np.random.default_rng(11)
sr = 8000
t = np.arange(3000) / sr
y = np.sin(2 * np.pi * (100 * t + 2000 * t**2)) + 0.1 * rng.normal(size=t.size)
y2 = np.stack([y, rng.normal(size=t.size)])
save("y", y)
save("y2", y2)
base = dict(sr=sr, hop_length=256, res_type="fft")

wavelet = librosa.filters.wavelet

def exact(on):
    """Python rounds its filters to complex64, which leaves errors of about 1e-7 that hide smaller ones."""
    librosa.filters.wavelet = (lambda **kw: wavelet(**{"dtype": np.complex128, **kw})) if on else wavelet

# name -> options of cqt. The Blood test repeats this table.
CQT = {
    "plain": (y, dict(n_bins=72)),
    "poly": (y, dict(n_bins=72, res_type="polyphase")),
    "stereo": (y2, dict(n_bins=30, fmin=100.0, hop_length=512)),
    "early": (y2, dict(n_bins=14, fmin=40.0, hop_length=512)),
    "early_raw": (y2, dict(n_bins=14, fmin=40.0, hop_length=512, scale=False)),
    "odd_hop": (y, dict(n_bins=40, hop_length=301, tuning=0.3)),
    "one": (y, dict(n_bins=1, fmin=220.0)),
    "auto": (y, dict(n_bins=None, fmin=300.0, bins_per_octave=7)),
    "opts": (y, dict(n_bins=25, fmin=150.0, filter_scale=0.5, norm=2, sparsity=0.2, window="hamming", scale=False, pad_mode="reflect", tuning=-0.4)),
    "nonorm": (y, dict(n_bins=13, fmin=150.0, norm=None, sparsity=0.0, pad_mode="edge")),
}
VQT = {
    "erb": dict(n_bins=60, fmin=50.0),
    "gamma": dict(n_bins=40, fmin=60.0, gamma=15.0),
    "ji5": dict(n_bins=26, fmin=110.0, intervals="ji5"),
    "pyth": dict(n_bins=None, fmin=400.0, intervals="pythagorean", bins_per_octave=5, gamma=3.0),
    "ratios": dict(n_bins=9, fmin=200.0, intervals=[1, 1.5, 1.25, 1.75], gamma=0),
}
exact(True)
for name, (x, kw) in CQT.items():
    save("cqt_" + name, librosa.cqt(x, **{**base, **kw}))
for name, kw in VQT.items():
    save("vqt_" + name, librosa.vqt(y, **{**base, **kw}))
exact(False)
save("f32_cqt", librosa.cqt(y, **{**base, **CQT["poly"][1]}))
save("f32_vqt", librosa.vqt(y, **{**base, **VQT["erb"]}))
save("cqt_soxr", librosa.cqt(y, sr=sr, hop_length=256, n_bins=72))
