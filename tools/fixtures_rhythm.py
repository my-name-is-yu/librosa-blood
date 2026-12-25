"""Fixtures for librosa.onset, librosa.beat and the rhythm features of librosa.feature."""
import warnings
import numpy as np
import scipy.stats
import librosa
from fixture import save as _save

warnings.simplefilter("ignore")
rng = np.random.default_rng(5)

def save(name, value):
    value = np.asarray(value)
    _save("rhythm/" + name, value if np.iscomplexobj(value) else value.astype(np.float64))

onset, beat, feature = librosa.onset, librosa.beat, librosa.feature

# Onset strength of spectrograms
S = rng.random((2, 9, 14)) * 10 - 3
R = rng.random((2, 9, 14)) * 10 - 3
Z = rng.standard_normal((2, 9, 14)) + 1j * rng.standard_normal((2, 9, 14))
Z[0, 3, 4:7] = 0
save("s", S)
save("s_ref", R)
save("z", Z)
save("os_default", onset.onset_strength(S=S))
save("os_left", onset.onset_strength(S=S, center=False))
save("os_lag", onset.onset_strength(S=S, lag=3, center=False))
save("os_max", onset.onset_strength(S=S, max_size=3))
save("os_max4", onset.onset_strength(S=S, max_size=4))
save("os_ref", onset.onset_strength(S=S, S_ref=R, max_size=3, center=False))
save("os_detrend", onset.onset_strength(S=S, detrend=True))
save("os_detrend_left", onset.onset_strength(S=S, detrend=True, center=False))
save("os_shift", onset.onset_strength(S=S, n_fft=1000, hop_length=100))
save("os_median", onset.onset_strength(S=S, aggregate=np.median))
save("os_flux_z", onset.onset_strength(S=Z, mode="flux"))
save("os_z", onset.onset_strength(S=Z, center=False))
save("os_z_lag", onset.onset_strength(S=Z, lag=2, detrend=True))
save("multi_all", onset.onset_strength_multi(S=S, aggregate=False))
save("multi_bounds", onset.onset_strength_multi(S=S, channels=[0, 2, 3, 7, 40]))
save("multi_slices", onset.onset_strength_multi(S=S, channels=[slice(0, 4), slice(1, 9, 3)], aggregate=np.max))
save("multi_z", onset.onset_strength_multi(S=Z, channels=[0, 4, 9]))

# A click track, with noise, that speeds up from 120 to 150 BPM
sr = 8000
times = [0.25]
while times[-1] < 5.4:
    times.append(times[-1] + 60 / (120 if times[-1] < 3 else 150))
y = librosa.clicks(times=times, sr=sr, length=6 * sr, click_freq=700.0) + 1e-3 * rng.standard_normal(6 * sr)
y = np.round(y * 30000)
_save("rhythm/clicks", y.astype(np.int16))
y = y / 30000
# Mel filters are single precision unless told otherwise.
wide = {"dtype": np.float64}
save("os_audio", onset.onset_strength(y=y, sr=sr, hop_length=128, **wide))
save("os_audio_kw", onset.onset_strength(y=y, sr=sr, n_fft=512, hop_length=100, n_mels=20, fmax=3000.0, top_db=60.0, **wide))
save("os_audio_nodb", onset.onset_strength(y=y, sr=sr, n_fft=512, hop_length=128, top_db=None, **wide))
save("os_audio_stft", onset.onset_strength(y=y, sr=sr, n_fft=512, hop_length=128, feature=librosa.stft))
save("os_audio_stft_kw", onset.onset_strength(y=y, sr=sr, n_fft=512, hop_length=128, feature=librosa.stft, win_length=300))
save("os_audio_z", onset.onset_strength(y=y, sr=sr, n_fft=512, hop_length=128, mode="complex"))
save("os_audio_multi", onset.onset_strength_multi(y=np.stack([y[:20000], y[20000:40000]]), sr=sr, hop_length=400, channels=[0, 40, 128], aggregate=np.median, **wide))

def detect(name, **kw):
    save("od_" + name, onset.onset_detect(**kw))

env = onset.onset_strength(y=y, sr=sr, hop_length=128)
detect("frames", y=y, sr=sr, hop_length=128)
detect("time", y=y, sr=sr, hop_length=128, units="time")
detect("samples", y=y, sr=sr, hop_length=128, units="samples", backtrack=True)
E1 = rng.random(300) ** 3 * 4 + 1
E2 = np.stack([rng.random(150), rng.random(150) ** 6 * 50])
save("e1", E1)
save("e2", E2)
detect("e1", onset_envelope=E1)
detect("e1_slow", onset_envelope=E1, sr=44100, hop_length=64)
detect("e1_raw", onset_envelope=E1, normalize=False)
detect("e1_bt", onset_envelope=E1, backtrack=True)
detect("e1_energy", onset_envelope=E1, backtrack=True, energy=E1[::-1])
detect("e1_pick", onset_envelope=E1, pre_max=2, post_max=3, pre_avg=5, post_avg=6, wait=4, delta=0.2)
detect("e1_count", onset_envelope=E1, sr=44100, method="dp_count")
detect("e1_value", onset_envelope=E1, sr=44100, method="dp_value")
detect("e2_dense", onset_envelope=E2, sparse=False)
save("backtrack", onset.onset_backtrack(np.array([0, 1, 50, 7, 299]), E1))

# Tempograms
ENV = np.abs(rng.standard_normal((2, 40)))
save("env", ENV)
for w in (1, 2, 15, 16, 45):
    save(f"tg_{w}", feature.tempogram(onset_envelope=ENV, win_length=w))
save("tg_left", feature.tempogram(onset_envelope=ENV, win_length=13, center=False))
save("tg_norm", feature.tempogram(onset_envelope=ENV, win_length=12, window="hamming", norm=2))
save("tg_raw", feature.tempogram(onset_envelope=ENV - 1, win_length=12, norm=None))
save("tg_audio", feature.tempogram(y=y[:16000], sr=sr, hop_length=400, win_length=24))
for w in (1, 15, 16):
    save(f"ftg_{w}", feature.fourier_tempogram(onset_envelope=ENV, win_length=w))
save("ftg_left", feature.fourier_tempogram(onset_envelope=ENV, win_length=16, center=False, window="hamming"))
save("ftg_audio", feature.fourier_tempogram(y=y[:16000], sr=sr, hop_length=400, win_length=24))
save("htg", feature.hybrid_tempogram(onset_envelope=ENV, win_length=16))
save("htg_left", feature.hybrid_tempogram(onset_envelope=ENV, win_length=15, center=False, window="hamming", kind="nearest", fill_value=(0.5, 2.0)))
save("htg_cubic", feature.hybrid_tempogram(onset_envelope=ENV, win_length=16, kind="cubic", fill_value="extrapolate"))
save("htg_audio", feature.hybrid_tempogram(y=y[:16000], sr=sr, hop_length=400, win_length=24))

# Priors and tempo
bpms = np.array([np.inf, 300.0, 299.9, 120.0, 60.0, 5.0, 0.0])
PRIORS = {
    "lognorm": scipy.stats.lognorm(s=1, loc=np.log(120), scale=120),
    "lognorm2": scipy.stats.lognorm(s=0.3, scale=90),
    "uniform": scipy.stats.uniform(60, 240),
    "norm": scipy.stats.norm(100, 30),
}
for k, p in PRIORS.items():
    save("prior_" + k, p.logpdf(bpms))

def tempo(name, **kw):
    save("tempo_" + name, feature.tempo(**kw))

BIG = np.abs(np.stack([np.sin(np.arange(260) * np.pi / 21), np.sin(np.arange(260) * np.pi / 33)])) ** 8 + 0.1 * rng.random((2, 260))
save("big", BIG)
tempo("big", onset_envelope=BIG)
tempo("dynamic", onset_envelope=BIG, aggregate=None, ac_size=2.0)
tempo("median", onset_envelope=BIG, aggregate=np.median, ac_size=3.0, start_bpm=60, std_bpm=0.5)
tempo("max", onset_envelope=BIG, max_tempo=100.0)
tempo("nomax", onset_envelope=np.stack([E1, np.zeros(300)]), max_tempo=None, start_bpm=2000.0)
for k, p in PRIORS.items():
    tempo(k, onset_envelope=BIG, prior=p, aggregate=None, ac_size=4.0)
tempo("audio", y=y, sr=sr, hop_length=128, ac_size=4.0)
tempo("tg", tg=feature.tempogram(onset_envelope=ENV, win_length=16), sr=4000, hop_length=500)

# Ratios
TG = feature.tempogram(onset_envelope=ENV, win_length=16)
F = librosa.tempo_frequencies(16)
save("tgr", feature.tempogram_ratio(tg=TG[0]))
save("tgr_multi", feature.tempogram_ratio(tg=TG, freqs=F))
save("tgr_env", feature.tempogram_ratio(onset_envelope=BIG[0], win_length=100, window="hamming", norm=1, start_bpm=80, std_bpm=0.4, max_tempo=200.0, center=False, aggregate=np.mean))
save("tgr_audio", feature.tempogram_ratio(y=y[:16000], sr=sr, hop_length=400, win_length=24, prior=PRIORS["norm"]))
BPM = rng.random(40) * 700 + 150
save("bpm", BPM)
save("tgr_bpm", feature.tempogram_ratio(tg=TG, freqs=F, bpm=BPM, factors=[0.5, 1.0, 1.7], fill_value=-1.0))
save("tgr_one", feature.tempogram_ratio(tg=TG, freqs=F, bpm=np.array([[500.0], [700.0]]), factors=[0.5, 1.0]))
for kind in ("nearest", "nearest-up", "zero", "previous", "next", "quadratic", "cubic"):
    save("tgr_" + kind, feature.tempogram_ratio(tg=TG, freqs=F, bpm=BPM, factors=[0.5, 1.0, 1.7], kind=kind))
VARY = np.sort(rng.random(TG.shape) * 900 + 100, axis=-2)
VARY[0, 4, :9] = VARY[0, 5, :9]
VARY[1, 2, 3] = np.nan
save("vary", VARY)
save("tgr_vary", feature.tempogram_ratio(tg=TG, freqs=VARY, bpm=BPM, factors=[0.5, 1.0, 1.7]))

save("met", feature.metrogram(tg=TG[:, 1:], freqs=F[1:]))
save("met_inf", feature.metrogram(tg=TG, freqs=F))
save("met_none", feature.metrogram(tg=TG[:, 1:], freqs=F[1:], factors=[0.5, 2.0], aggregate=None, fill_value=0.25, kind="cubic"))
save("met_max", feature.metrogram(tg=TG[0, 1:], freqs=F[1:], aggregate=np.max))
save("met_vary", feature.metrogram(tg=TG[0], freqs=VARY[0], factors=[0.5, 1.5]))
FTG = feature.fourier_tempogram(onset_envelope=ENV, win_length=16)
FF = librosa.fourier_tempo_frequencies(win_length=16)
save("met_z", feature.metrogram(tg=FTG, freqs=FF))
save("met_z_none", feature.metrogram(tg=FTG, freqs=FF, factors=[0.5, 2.0], aggregate=None, fill_value=0.25))

# Beats
def track(name, **kw):
    tempo, beats = beat.beat_track(**kw)
    save("bt_" + name + "_t", tempo)
    save("bt_" + name + "_b", beats)

track("audio", y=y, sr=sr, hop_length=128)
track("audio_time", y=y, sr=sr, hop_length=128, units="time")
track("audio_samples", y=y, sr=sr, hop_length=128, units="samples", trim=False)
track("audio_dense", y=np.stack([y[:24000], y[24000:]]), sr=sr, hop_length=128, sparse=False)
track("big", onset_envelope=BIG, sparse=False)
track("tight", onset_envelope=E1, tightness=1000.0)
track("loose", onset_envelope=E1, tightness=0.1, bpm=100.0, trim=False)
track("start", onset_envelope=E1, start_bpm=60.0)
track("prior", onset_envelope=E1, prior=PRIORS["norm"])
for b in (55, 77, 126, 133, 200, 420, 700, 1100):
    track(f"bpm{b}", onset_envelope=E1, bpm=float(b))
DYN = np.linspace(60, 240, 300)
save("dyn", DYN)
track("dynamic", onset_envelope=E1, bpm=DYN)
track("dynamic_multi", onset_envelope=E2, bpm=np.stack([DYN[:150], DYN[150:]]), sparse=False)
track("dynamic_shared", onset_envelope=E2, bpm=DYN[None, 100:250], sparse=False, trim=False)
track("channel_bpm", onset_envelope=E2, bpm=np.array([100.0, 170.0]), sparse=False)
track("dynamic_slow", onset_envelope=E1[:40], bpm=np.full(40, 60.0))
track("instant", onset_envelope=E1[:20], bpm=1e6)

def pulse(name, **kw):
    save("plp_" + name, beat.plp(**kw))

pulse("default", onset_envelope=BIG)
pulse("odd", onset_envelope=BIG, win_length=95)
pulse("limits", onset_envelope=BIG, win_length=96, tempo_min=None, tempo_max=200.0)
pulse("open", onset_envelope=BIG, win_length=96, tempo_min=90.0, tempo_max=None)
pulse("prior", onset_envelope=BIG, win_length=96, prior=PRIORS["lognorm"])
pulse("uniform", onset_envelope=BIG, win_length=96, prior=PRIORS["uniform"])
pulse("audio", y=y, sr=sr, hop_length=128, win_length=192)

# The pulse train of librosa's own tests, end to end
P = np.zeros(5 * 22050)
P[:: 22050 // 2] = 1
track("pulse", y=P)
track("pulse_time", y=P, units="time")
detect("pulse", y=P, units="time")
