"""Fixtures for core/pitch: run with the Python librosa environment."""
import warnings
import numpy as np
import librosa
from fixture import save as _save

warnings.simplefilter("ignore")

def save(name, value):
    _save("pitch/" + name, value)

rng = np.random.default_rng(11)
sr = 8000
t = np.arange(900) / sr
tones = sum(a * np.sin(2 * np.pi * f * t) for a, f in [(1, 447.0), (0.5, 902.0), (0.3, 1795.0)])
y = tones + 0.02 * rng.normal(size=t.size)
y2 = np.stack([y, np.sin(2 * np.pi * (250 * t + 1500 * t**2)) + 0.05 * rng.normal(size=t.size)])
save("y2", y2)

PIP = {
    "default": (y2[0], dict()),
    "stereo": (y2, dict(n_fft=128, hop_length=100)),
    "left": (y2, dict(n_fft=128, hop_length=100, win_length=90, window="hamming", center=False)),
    "reflect": (y2, dict(n_fft=128, hop_length=100, pad_mode="reflect", threshold=0.4)),
    "wide": (y2, dict(n_fft=128, hop_length=100, fmin=0, fmax=1e9, threshold=0)),
    "narrow": (y2, dict(n_fft=128, hop_length=100, fmin=437.5, fmax=1812.5)),
    "value": (y2, dict(n_fft=128, hop_length=100, ref=-2.0)),
    "mean": (y2, dict(n_fft=128, hop_length=100, ref=np.mean, threshold=1.5)),
    "median": (y2, dict(n_fft=128, hop_length=100, ref=np.median, threshold=3)),
    "none": (y2, dict(n_fft=128, hop_length=100, fmin=3000, fmax=3000)),
}
for name, (x, kw) in PIP.items():
    if name == "default":
        kw["n_fft"] = 256
    p, m = librosa.piptrack(y=x, sr=sr, **kw)
    save(f"pip_{name}_p", p)
    save(f"pip_{name}_m", m)

S = np.round(rng.normal(size=(2, 9, 12)), 1)
save("s", S)
p, m = librosa.piptrack(S=S, sr=1000, n_fft=None, fmin=60, fmax=400)
save("pip_s_p", p); save("pip_s_m", m)
# Nine bins also come from an odd frame length, as long as the last bin holds no peak.
p, m = librosa.piptrack(S=S, sr=1000, n_fft=17, fmin=60, fmax=400)
save("pip_odd_p", p); save("pip_odd_m", m)

freqs = np.concatenate([440 * 2 ** ((rng.integers(-30, 30, 200) + 0.13 + 0.02 * rng.normal(size=200)) / 12), [0, -5, np.nan, 1e-300]])
save("freqs", freqs)
save("tuning", np.array([
    librosa.pitch_tuning(freqs),
    librosa.pitch_tuning(freqs, resolution=1e-3),
    librosa.pitch_tuning(freqs, resolution=0.07, bins_per_octave=17),
    librosa.pitch_tuning(freqs, resolution=0.4, bins_per_octave=36),
    librosa.pitch_tuning(freqs, resolution=3),
    librosa.pitch_tuning([0, -1.0]),
]))
save("tuning_midi", np.array([
    [librosa.pitch_tuning(librosa.midi_to_hz(d + np.arange(128)), resolution=r) for d in (-0.5, -0.375, -0.25, 0, 0.25, 0.375)]
    for r in (1e-2, 1e-3)
]))
save("estimate", np.array([
    librosa.estimate_tuning(y=y2, sr=sr),
    librosa.estimate_tuning(y=y2[0], sr=sr, n_fft=512, resolution=0.001, bins_per_octave=24),
    librosa.estimate_tuning(y=y2, sr=sr, n_fft=256, fmax=1000, hop_length=50),
    librosa.estimate_tuning(S=np.abs(librosa.stft(y2, n_fft=512)), sr=sr),
    librosa.estimate_tuning(y=np.zeros(4000), sr=sr),
]))
