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
save("cqt_tuned", librosa.cqt(y, n_bins=20, fmin=200.0, tuning=None, **base))
PSEUDO = {
    "plain": (y, dict(n_bins=30, fmin=150.0)),
    "stereo": (y2, dict(n_bins=None, fmin=300.0, bins_per_octave=9, scale=False, tuning=0.2, hop_length=500, norm=2)),
    "one": (y, dict(n_bins=1, fmin=200.0, sparsity=0.1, window="hamming", pad_mode="reflect", filter_scale=0.7)),
}
for name, (x, kw) in PSEUDO.items():
    kw = {**base, **kw}
    kw.pop("res_type")
    save("pseudo_" + name, librosa.pseudo_cqt(x, **kw))
HYBRID = {
    "both": (y2, dict(n_bins=50, fmin=100.0, tuning=0.2)),
    "raw": (y, dict(n_bins=None, fmin=100.0, scale=False, sparsity=0.05)),
    "full": (y, dict(n_bins=10, fmin=100.0, hop_length=100)),
    "pseudo": (y, dict(n_bins=10, fmin=800.0, tuning=None)),
}
for name, (x, kw) in HYBRID.items():
    save("hybrid_" + name, librosa.hybrid_cqt(x, **{**base, **kw}))

# icqt also rounds in `sparsify_rows`.
sparsify = librosa.util.sparsify_rows
librosa.util.sparsify_rows = lambda x, quantile, dtype: sparsify(x, quantile=quantile, dtype=np.complex128)
C = librosa.cqt(y2, n_bins=40, fmin=60.0, **base)
save("c", C)
kw = dict(fmin=60.0, **base)
save("icqt_plain", librosa.icqt(C, **kw))
save("icqt_length", librosa.icqt(C, length=2900, **{**kw, "res_type": "polyphase"}))
save("icqt_short", librosa.icqt(C[0], length=700, scale=False, **kw))
save("icqt_opts", librosa.icqt(C[0], **{**kw, "bins_per_octave": 15, "tuning": 0.3, "filter_scale": 0.6, "norm": 2, "sparsity": 0.1, "window": "hamming", "hop_length": 146}))
save("icqt_zero", librosa.icqt(C[0, :1], length=0, **kw))
# griffinlim_cqt keeps its phases in complex64 whatever is done here.
M = np.abs(C)
save("gl_zero", librosa.griffinlim_cqt(M, n_iter=3, init=None, **kw))
save("gl_plain", librosa.griffinlim_cqt(M[0], n_iter=2, init=None, momentum=0, length=2816, pad_mode="reflect", scale=False, **kw))
save("gl_none", librosa.griffinlim_cqt(M[0], n_iter=0, init=None, tuning=0.1, **kw))
librosa.util.sparsify_rows = sparsify
exact(False)
save("f32_cqt", librosa.cqt(y, **{**base, **CQT["poly"][1]}))
save("f32_vqt", librosa.vqt(y, **{**base, **VQT["erb"]}))
save("cqt_soxr", librosa.cqt(y, sr=sr, hop_length=256, n_bins=72))
save("f32_icqt", librosa.icqt(C, **kw))
save("icqt_soxr", librosa.icqt(C[0], **{**kw, "res_type": "soxr_hq"}))
