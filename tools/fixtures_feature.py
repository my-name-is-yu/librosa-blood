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
ODD = dict(n_fft=201, hop_length=350, win_length=150, window="hamming", center=False)
PAD = dict(n_fft=256, hop_length=500, pad_mode="reflect")
S = np.abs(librosa.stft(y, **STFT))
save("S", S)

# Mel
save("mel", feature.melspectrogram(y=y, sr=sr, n_mels=20, **STFT, **F64))
save("mel_odd", feature.melspectrogram(y=y, sr=sr, n_mels=12, power=1.0, fmin=100, fmax=3000, htk=True, norm=None, **ODD, **F64))
save("mel_pad", feature.melspectrogram(y=y, sr=sr, n_mels=20, **PAD, **F64))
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
save("zcr_mean", feature.zero_crossing_rate(y, frame_length=64, hop_length=300, threshold=0.7, ref_magnitude=np.mean, pad=True))
save("zcr_default", feature.zero_crossing_rate(y[0]))

# Other frequency scales
save("logfreq", feature.logfrequency_spectrogram(y=y, sr=sr, **STFT))
save("logfreq_odd", feature.logfrequency_spectrogram(y=y, sr=sr, power=1.0, n_bins=30, bins_per_octave=9, fmin=90, tuning=None, filter_window="hann", norm=None, **ODD))
save("logfreq_given", feature.logfrequency_spectrogram(S=S, sr=sr, tuning=0.3, n_bins=20, fmin=220))
save("pitch", feature.pitch_spectrogram(y=y, sr=sr, **STFT))
save("pitch_odd", feature.pitch_spectrogram(y=y, sr=sr, power=1.0, n_pitches=30, fmin=90, tuning=None, filter_window="triangle", norm="slaney", **ODD))
save("pitch_just", feature.pitch_spectrogram(S=S, sr=sr, tuning=None, n_pitches=30, fmin=300, intervals="ji5", norm=1))

# Chroma
save("chroma_stft", feature.chroma_stft(y=y, sr=sr, **STFT, **F64))
save("chroma_stft_odd", feature.chroma_stft(y=y, sr=sr, norm=None, tuning=0.2, n_chroma=24, ctroct=4, octwidth=None, base_c=False, **ODD, **F64))
save("chroma_stft_S", feature.chroma_stft(S=S, sr=sr, norm=1, **F64))
C = np.abs(rng.normal(size=(2, 50, 9)))
C[0, :, 4] = 0
save("C", C)
save("chroma_C", feature.chroma_cqt(C=C, bins_per_octave=24))
save("chroma_C_opt", feature.chroma_cqt(C=C, bins_per_octave=20, n_chroma=10, fmin=50, norm=2, threshold=2.5, window=np.array([1, 2, 1])))
save("chroma_C_none", feature.chroma_cqt(C=C, bins_per_octave=None, norm=None, threshold=None))
save("cens_C", feature.chroma_cens(C=C, bins_per_octave=12))
save("cens_C_opt", feature.chroma_cens(C=C, bins_per_octave=24, fmin=70, norm=None, win_len_smooth=4, smoothing_window="hamming"))
# The ends of a Blackman window are rounding errors, which do not take part in the smoothing.
CS = C.copy()
CS[0, :, 2] = 0
save("CS", CS)
save("cens_C_blackman", feature.chroma_cens(C=CS, bins_per_octave=12, norm=1, win_len_smooth=1, smoothing_window="blackman"))
save("cens_C_raw", feature.chroma_cens(C=C, bins_per_octave=24, win_len_smooth=None))
save("chroma_V", feature.chroma_vqt(V=C, intervals="ji3", bins_per_octave=10))
save("chroma_V_opt", feature.chroma_vqt(V=C, intervals=[1, 1.25, 1.5, 1.8], fmin=100, norm=1, threshold=9.0))
save("tonnetz_C", feature.tonnetz(chroma=C[:, :12]))
save("tonnetz_C7", feature.tonnetz(chroma=C[:, :7]))
# An odd hop keeps Python from resampling.
Q = dict(y=y, sr=sr, fmin=130.0, hop_length=501, n_octaves=3)
save("chroma_cqt", feature.chroma_cqt(bins_per_octave=24, tuning=0.1, **Q))
save("chroma_hybrid", feature.chroma_cqt(cqt_mode="hybrid", **Q))
save("cens", feature.chroma_cens(win_len_smooth=2, norm=np.inf, **Q))
save("chroma_vqt", feature.chroma_vqt(intervals="pythagorean", gamma=3.0, **Q))
save("chroma_vqt_ratios", feature.chroma_vqt(intervals=[1, 1.2, 1.5], **Q))
save("tonnetz", feature.tonnetz(**Q))
save("chroma_cqt_even", feature.chroma_cqt(y=y[0], sr=sr, n_octaves=6))

# Utilities
D = rng.normal(size=(2, 11, 12))
save("D", D)
save("delta", feature.delta(D))
save("delta_first", feature.delta(D, width=5, order=2, axis=1, polyorder=3, delta=0.5))
for mode in ("nearest", "mirror", "constant", "wrap"):
    save("delta_" + mode, feature.delta(D[..., :5], width=7, mode=mode, cval=2.0))
save("stack", feature.stack_memory(D))
save("stack_back", feature.stack_memory(D, n_steps=4, delay=-5, constant_values=[7.0]))
save("stack_edge", feature.stack_memory(D[0], n_steps=3, delay=5, mode="edge"))
save("stack_reflect", feature.stack_memory(D[0, 0], n_steps=3, delay=-2, mode="reflect"))

# Inversion
inverse = feature.inverse
save("inv_mel", inverse.mel_to_stft(feature.melspectrogram(S=S**2, sr=sr, n_mels=20, **F64), sr=sr, n_fft=256))
save("inv_mel_odd", inverse.mel_to_stft(feature.melspectrogram(S=S, sr=sr, n_mels=12, **F64), sr=sr, n_fft=201, power=1.5, fmin=50, fmax=3500, htk=True, norm=None))
cc = feature.mfcc(S=logmel[..., :5], n_mfcc=8, lifter=5)
save("cc", cc)
for kind in (1, 2, 3, 4):
    save(f"inv_mfcc_{kind}", inverse.mfcc_to_mel(cc, n_mels=15, dct_type=kind, lifter=5, ref=2.0))
save("inv_mfcc", inverse.mfcc_to_mel(cc, n_mels=6, norm=None))
save("inv_logfreq", inverse.logfrequency_to_stft(feature.logfrequency_spectrogram(S=S**2, sr=sr), sr=sr, n_fft=256))
save("inv_logfreq_opt", inverse.logfrequency_to_stft(S[:, 5:25], sr=sr, n_fft=201, power=1.0, n_bins=20, bins_per_octave=6, fmin=100, tuning=0.2, filter_window="hann", norm=None))
save("inv_pitch", inverse.pitch_to_stft(feature.pitch_spectrogram(S=S**2, sr=sr), sr=sr, n_fft=256))
save("inv_pitch_opt", inverse.pitch_to_stft(S[:, 5:25], sr=sr, n_fft=201, power=1.0, n_pitches=20, bins_per_octave=6, fmin=200, intervals="ji5", tuning=0.2, filter_window="triangle", norm="slaney"))
