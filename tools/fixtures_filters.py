"""Fixtures for librosa.filters: run with the Python librosa environment."""
import warnings
import numpy as np
from librosa import filters
from fixture import save as _save

warnings.simplefilter("ignore")
F = np.float64

def save(name, value):
    _save("filters/" + name, value)

save("mel", filters.mel(sr=8000, n_fft=256, n_mels=20, dtype=F))
save("mel_htk", filters.mel(sr=8000, n_fft=256, n_mels=16, fmin=100, fmax=3000, htk=True, norm=None, dtype=F))
save("mel_l1", filters.mel(sr=8000, n_fft=128, n_mels=10, norm=1, dtype=F))
save("mel_inf", filters.mel(sr=8000, n_fft=128, n_mels=40, norm=np.inf, dtype=F))
save("mel_l3", filters.mel(sr=8000, n_fft=128, n_mels=10, norm=3, dtype=F))

save("chroma", filters.chroma(sr=8000, n_fft=256, dtype=F))
save("chroma_24", filters.chroma(sr=8000, n_fft=129, n_chroma=24, tuning=0.3, ctroct=4, octwidth=1, norm=1, base_c=False, dtype=F))
save("chroma_13", filters.chroma(sr=8000, n_fft=128, n_chroma=13, octwidth=None, norm=None, dtype=F))

f_in = np.linspace(0, 2000, 60)
f_out = np.array([100.0, 220.0, 400.0, 900.0, 1500.0])
save("f_in", f_in)
save("f_out", f_out)
WINDOWS = {"triangle": "triangle", "boxcar": "boxcar", "hann": "hann", "cosine": "cosine", "gaussian": "gaussian", "custom": lambda u: 1 - u**2}
for name, w in WINDOWS.items():
    save("ff_" + name, filters.frequency_filterbank(f_in, f_out, window=w, norm="slaney", dtype=F))
    save("ff_log_" + name, filters.frequency_filterbank(f_in, f_out, window=w, scale="log", norm="slaney", dtype=F))
    save("ff_bw_" + name, filters.frequency_filterbank(f_in, f_out, window=w, bandwidths=[90, 100, 150, 300, 800], norm=2, dtype=F))
    save("basis_" + name, filters.pitch_basis(freq_in=f_in, n_pitches=7, fmin=150, window=w, dtype=F))
save("ff_log_bw", filters.frequency_filterbank(f_in, f_out, bandwidths=0.5, scale="log", dtype=F))

save("logf", filters.logfrequency(sr=4000, n_fft=64, dtype=F))
save("logf_opts", filters.logfrequency(freq_in=f_in, bins_per_octave=6, fmin=60, tuning=0.4, window="hann", norm=None, dtype=F))
save("logf_n", filters.logfrequency(sr=4000, n_fft=256, n_bins=9, fmin=200, dtype=F))

save("pitch", filters.pitch_filterbank(sr=4000, n_fft=48, dtype=F))
save("pitch_ji5", filters.pitch_filterbank(freq_in=f_in, n_pitches=30, intervals="ji5", window="triangle", norm="slaney", dtype=F))
save("pitch_ratios", filters.pitch_filterbank(freq_in=f_in, n_pitches=12, fmin=100, intervals=[1, 1.25, 1.5], window="hann", norm=1, dtype=F))
save("pitch_tuned", filters.pitch_filterbank(freq_in=f_in, n_pitches=20, bins_per_octave=24, tuning=0.4, fmin=300, dtype=F))

save("dct_basis", filters._dct_residual_basis(20, 6, dtype=F))
save("dct_basis_raw", filters._dct_residual_basis(9, 3, norm=None, dtype=F))
save("basis_default", filters.pitch_basis(sr=4000, n_fft=64, n_pitches=24, dtype=F))
save("basis_harm", filters.pitch_basis(freq_in=f_in, n_pitches=5, fmin=100, harmonics=[1, 2, 3.5], harmonic_weights=[1, 0.5, 0.3], offset=0, n_residual=0, norm=None, dtype=F))
residual = np.linspace(1, 2, 60)
save("residual", residual)
save("basis_residual", filters.pitch_basis(freq_in=f_in, n_pitches=5, fmin=100, harmonics=[1, 2], residual=residual, norm=1, dtype=F))

freqs = 110 * 2.0 ** (np.arange(8) / 4)
save("freqs", freqs)
save("rel_bw", filters._relative_bandwidth(freqs=freqs))
for name, kw in {
    "default": {},
    "gamma": dict(gamma=20, filter_scale=0.5, sr=8000),
    "erb": dict(gamma=None, sr=8000, window="hamming"),
    "alpha": dict(alpha=0.2, window=("kaiser", 5.0)),
}.items():
    lengths, cutoff = filters.wavelet_lengths(freqs=freqs, **kw)
    save("lengths_" + name, np.append(lengths, cutoff))
for name, kw in {
    "default": dict(sr=4000),
    "nopad": dict(sr=4000, pad_fft=False, norm=2, gamma=10, filter_scale=0.7, window="hamming"),
    "raw": dict(sr=4000, norm=None, alpha=0.4),
}.items():
    basis, _ = filters.wavelet(freqs=freqs, dtype=np.complex128, **kw)
    save("wavelet_" + name, basis)

TABLE = ["boxcar", "triangle", "bartlett", "barthann", "parzen", "bohman", "hann", "hamming", "blackman", "blackmanharris", "nuttall", "flattop", "cosine"]
save("bandwidths", np.array([filters.window_bandwidth(w) for w in TABLE] + [filters.window_bandwidth(("tukey", 0.3)), filters.window_bandwidth(("kaiser", 8.0), n=300)]))

save("p2c", filters.pitch_to_chroma(40, dtype=F))
save("p2c_opts", filters.pitch_to_chroma(50, bins_per_octave=36, n_chroma=12, fmin=100, base="G", dtype=F))
save("p2c_24", filters.pitch_to_chroma(30, bins_per_octave=24, n_chroma=24, base=5, dtype=F))
save("p2c_window", filters.pitch_to_chroma(50, bins_per_octave=36, window=np.array([0.2, 0.5, 1, 0.25]), dtype=F))
save("p2c_window2", filters.pitch_to_chroma(30, window=np.arange(6.0).reshape(3, 2), dtype=F))
save("cq2c_a", filters.cq_to_chroma(40, base_c=False, dtype=F))

save("mr", np.stack(filters.mr_frequencies(0.25)))

save("wss", filters.window_sumsquare(window="hann", n_frames=6, hop_length=16, n_fft=64, dtype=F))
save("wss_opts", filters.window_sumsquare(window="hamming", n_frames=4, hop_length=10, win_length=31, n_fft=64, norm=1, dtype=F))

for name, args, kw in [
    ("diag", ("hann", 9), {}),
    ("diag_mean", ("hann", 8), dict(zero_mean=True)),
    ("diag_slope2", ("hann", 9), dict(slope=2.0)),
    ("diag_slope", ("triangle", 12), dict(slope=0.6, zero_mean=True)),
    ("diag_flat", ("boxcar", 7), dict(angle=0.0)),
    ("diag_anti", ("hamming", 8), dict(angle=3 * np.pi / 4)),
    ("diag_steep", ("hamming", 8), dict(angle=-1.2)),
]:
    save(name, filters.diagonal_filter(*args, **kw))

save("check", filters.checkerboard_kernel(6, dtype=F))
save("check_gauss", filters.checkerboard_kernel(9, window="gaussian", var=0.7, norm=2, dtype=F))
save("check_hann", filters.checkerboard_kernel(7, window="hann", norm=np.inf, zero_mean=True, dtype=F))
save("check_raw", filters.checkerboard_kernel(5, norm=None, dtype=F))

bank, _ = filters.semitone_filterbank(tuning=0.25, flayout="sos")
save("semitone_sos", np.concatenate([bank[k] for k in (0, 35, 36, 69, 70, 84)]))
rates = np.array([4000.0, 8000.0])
bank, _ = filters.semitone_filterbank(center_freqs=np.array([500.0, 1500.0]), sample_rates=rates, flayout="ba", Q=10, passband_ripple=2, stopband_attenuation=40)
save("semitone_ba", np.stack([np.stack(f) for f in bank]))
for ftype in ("butter", "cheby1", "cheby2"):
    bank, _ = filters.semitone_filterbank(center_freqs=np.array([500.0, 1500.0]), sample_rates=rates, flayout="sos", Q=10, passband_ripple=2, stopband_attenuation=40, ftype=ftype)
    save("semitone_" + ftype, np.stack(bank))
# Odd sizes, and slopes that put points right on the edge of the turned window.
for n in (2, 3, 13, 16):
    for slope in (0.5, 3.0):
        save(f"diag_{n}_{slope}", filters.diagonal_filter("hann" if n > 3 else "hamming", n, slope=slope))
save("mel_odd", filters.mel(sr=11025.5, n_fft=77, n_mels=9, fmin=133.3, norm=0.5, dtype=F))
save("basis_short", filters.pitch_basis(freq_in=[0.0, 50.0, 100.0], n_pitches=3, fmin=100, tuning=0.4, n_residual=2, norm=np.inf, dtype=F))
save("wavelet_short", filters.wavelet(freqs=freqs, sr=4000, filter_scale=0.02, pad_fft=False, alpha=0.4, dtype=np.complex128)[0])
