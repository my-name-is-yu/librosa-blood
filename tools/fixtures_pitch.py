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

# yin and pyin on two channels: a glide with a silent stretch, and a tone with noise.
u = np.arange(5000) / sr
glide = np.sin(2 * np.pi * (150 * u + 200 * u**2)) + 0.4 * np.sin(4 * np.pi * (150 * u + 200 * u**2))
glide[2400:3300] = 0
glide += 1e-3 * rng.normal(size=u.size)
hum = np.sign(np.sin(2 * np.pi * 221 * u)) * np.hanning(u.size) + 0.2 * rng.normal(size=u.size)
v2 = np.stack([glide, hum])
save("v2", v2)
base = dict(fmin=100, fmax=600, sr=sr, frame_length=512)
YIN = {
    "default": dict(),
    "left": dict(center=False, hop_length=100),
    "odd": dict(frame_length=401, hop_length=333, trough_threshold=0.3),
    "edge": dict(pad_mode="edge", trough_threshold=0),
    "reflect": dict(pad_mode="reflect", fmin=16, fmax=4000),
    "narrow": dict(fmin=150, fmax=153),
}
for name, kw in YIN.items():
    save("yin_" + name, librosa.yin(v2, **{**base, **kw}))
chirp = librosa.chirp(fmin=220, fmax=640, duration=1.0)
save("yin_chirp", librosa.yin(chirp, fmin=110, fmax=880, center=False, frame_length=1024, hop_length=512))
save("yin_silence", librosa.yin(np.zeros(1000), **base))

PYIN = {
    "default": dict(),
    "left": dict(center=False, hop_length=100, fill_na=-1),
    "guess": dict(fill_na=None, resolution=0.3, n_thresholds=37, frame_length=401),
    "exact": dict(transition_min_prob=None, resolution=0.5, pad_mode="reflect"),
    "prior": dict(beta_parameters=(1.5, 4.25), boltzmann_parameter=0.3, no_trough_prob=0.2, switch_prob=0.1),
    "slow": dict(max_transition_rate=5, transition_min_prob=1e-3, hop_length=64),
    "still": dict(max_transition_rate=0, resolution=0.25),
}
for name, kw in PYIN.items():
    f0, flag, prob = librosa.pyin(v2, **{**base, **kw})
    save(f"pyin_{name}_f", f0)
    save(f"pyin_{name}_v", flag.astype(float))
    save(f"pyin_{name}_p", prob)
f0, flag, prob = librosa.pyin(np.zeros(1000), **base)
save("pyin_silence_p", prob)

# The reference tracks in the tests directory of the Python repository, if LIBROSA_TESTS names it.
import os
import scipy.stats
tests = os.environ.get("LIBROSA_TESTS")
if tests:
    save("target_yin", np.load(os.path.join(tests, "pitch-yin.npy")).astype(float))
    save("target_pyin", np.load(os.path.join(tests, "pitch-pyin.npy")).astype(float))

xs = np.array([0, 1e-200, 1e-6, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1 - 1e-9, 1])
shapes = np.array([(2, 18), (1, 1), (0.5, 0.5), (1e-3, 30), (18, 2), (3.3, 0.02), (400, 700), (5e5, 5e5), (1e-9, 1e-9), (12, 1e4)])
save("beta_x", xs)
save("beta_shapes", shapes)
save("beta_cdf", np.array([scipy.stats.beta.cdf(xs, a, b) for a, b in shapes]))
