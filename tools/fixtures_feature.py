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

# Spectral: every feature is saved for a signal, with unusual framing, and for other options below.
odd = dict(y=y, **ODD)
for name in ("centroid", "bandwidth", "rolloff", "flatness", "contrast"):
    f = getattr(feature, "spectral_" + name)
    kw = {} if name == "flatness" else dict(sr=sr)
    if name == "contrast":
        kw.update(fmin=100, n_bands=5)
    save(name, f(y=y, **kw, **STFT))
    save(name + "_odd", f(**odd, **kw))
    save(name + "_default", f(y=y[0]))
save("poly", feature.poly_features(y=y, sr=sr, **STFT))
save("poly_odd", feature.poly_features(sr=sr, order=2, **odd))
save("poly_default", feature.poly_features(y=y[0]))

# One frequency per element: those of each frame lie on their own scale.
freq = np.linspace(0, 4000, 129)[:, None] * np.linspace(1, 1.4, S.shape[-1])
freqs = np.stack([freq, freq + 30])
save("freqs", freqs)
save("centroid_freqs", feature.spectral_centroid(S=S, freq=freqs))
save("centroid_freq2", feature.spectral_centroid(S=S, freq=freq))
save("bandwidth_freqs", feature.spectral_bandwidth(S=S, freq=freqs, p=3, norm=False))
save("bandwidth_given", feature.spectral_bandwidth(S=S, sr=sr, p=1.5, centroid=np.full((2, 1, S.shape[-1]), 700.0)))
save("rolloff_freqs", feature.spectral_rolloff(S=S, freq=freqs, roll_percent=0.2))
save("poly_freqs", feature.poly_features(S=S, freq=freqs, order=3))
save("poly_freq2", feature.poly_features(S=S, freq=freq, order=0))
save("flatness_power", feature.spectral_flatness(S=S, power=0.7, amin=0.3))
Z = np.abs(S)
Z[0, :, 2] = 0
Z[1, :, 3] = np.nan
Z[1, 5, 4] = np.inf
save("rolloff_nonfinite", feature.spectral_rolloff(S=Z, sr=sr))
save("flatness_nonfinite", feature.spectral_flatness(S=Z))
save("contrast_nonfinite", feature.spectral_contrast(S=Z, sr=sr, n_bands=3, top_db=None))
save("contrast_db", feature.spectral_contrast(S=S, sr=sr, n_bands=3, quantile=0.3, ref=np.max, top_db=10))
save("contrast_linear", feature.spectral_contrast(S=S, sr=sr, n_bands=3, quantile=0.7, linear=True))
# The first frequency is above fmin, and the bins are out of order.
f1 = np.roll(np.geomspace(250, 3900, 129), 40)
save("f1", f1)
save("contrast_freq", feature.spectral_contrast(S=S, sr=sr, freq=f1, fmin=300, n_bands=3))
save("contrast_wrap", feature.spectral_contrast(S=S, sr=sr, freq=np.sort(f1), fmin=125, n_bands=4, linear=True))

save("rms", feature.rms(y=y, frame_length=200, hop_length=300, dtype=np.float64))
save("rms_reflect", feature.rms(y=y, frame_length=201, hop_length=310, pad_mode="reflect", dtype=np.float64))
save("rms_median", feature.rms(y=y, frame_length=400, hop_length=310, pad_mode="median", dtype=np.float64))
save("rms_left", feature.rms(y=y, frame_length=201, hop_length=300, center=False, dtype=np.float64))
save("rms_default", feature.rms(y=y[0], dtype=np.float64))
save("rms_S", feature.rms(S=S, frame_length=256, dtype=np.float64))
save("rms_Sodd", feature.rms(S=S, frame_length=257, dtype=np.float64))
save("zcr", feature.zero_crossing_rate(y, frame_length=200, hop_length=300))
save("zcr_left", feature.zero_crossing_rate(y, frame_length=201, hop_length=310, center=False, pad=True, zero_pos=False, threshold=0.2, ref_magnitude=np.max))
save("zcr_median", feature.zero_crossing_rate(y, frame_length=201, hop_length=310, threshold=0.4, ref_magnitude=np.median))
save("zcr_default", feature.zero_crossing_rate(y[0]))
