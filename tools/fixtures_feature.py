"""Fixtures for feature: run with the Python librosa environment."""
import warnings
import numpy as np
import librosa
from librosa import feature
from fixture import save as _save

warnings.simplefilter("ignore")
F64 = dict(dtype=np.float64)

def save(name, value):
    _save("feature/" + name, value)

rng = np.random.default_rng(11)
sr = 8000
t = np.arange(2400) / sr
chirp = np.sin(2 * np.pi * (300 * t + 4000 * t**2)) + 0.05 * rng.normal(size=t.size)
y = np.stack([chirp, rng.normal(size=t.size) * np.linspace(0, 1, t.size)])
save("y", y)
STFT = dict(n_fft=256, hop_length=300)
# What the options of the tests call `small`.
ODD = dict(n_fft=201, hop_length=350, win_length=150, window="hamming", center=False)
PAD = dict(n_fft=256, hop_length=500, pad_mode="reflect")
S = np.abs(librosa.stft(y, **STFT))
save("S", S)

# Mel
save("mel", feature.melspectrogram(y=y, sr=sr, n_mels=20, **STFT, **F64))
save("mel_odd", feature.melspectrogram(y=y, sr=sr, n_mels=12, power=1.0, fmin=100, fmax=3000, htk=True, norm=None, **ODD, **F64))
save("mel_default", feature.melspectrogram(y=y[0], **F64))
save("mel_given", feature.melspectrogram(S=S, sr=sr, n_mels=10, norm=np.inf, **F64))
bad = S.copy()
bad[0, 3, 1] = np.inf
bad[1, 70, 2] = np.nan
save("mel_nonfinite", feature.melspectrogram(S=bad, sr=sr, n_mels=6, **F64))

save("mfcc", feature.mfcc(y=y, sr=sr, n_mels=20, **STFT, **F64))
save("mfcc_db", feature.mfcc(y=y, sr=sr, n_mels=20, n_mfcc=5, lifter=9.5, ref=np.max, top_db=20.0, mel_norm=None, **STFT, **F64))
save("mfcc_default", feature.mfcc(y=y[0], **F64))
logmel = librosa.power_to_db(feature.melspectrogram(y=y, sr=sr, n_mels=20, **STFT, **F64), top_db=None)
save("logmel", logmel)
for kind in (1, 2, 3, 4):
    for norm in ("backward", "ortho", "forward"):
        save(f"mfcc_{kind}_{norm}", feature.mfcc(S=logmel[..., :4], n_mfcc=9, dct_type=kind, norm=norm, lifter=3))
save("mfcc_many", feature.mfcc(S=logmel, n_mfcc=50))
