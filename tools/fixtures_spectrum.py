"""Fixtures for core/spectrum: run with the Python librosa environment."""
import warnings
import numpy as np
import librosa
from librosa.core.spectrum import _spectrogram
from fixture import save as _save

warnings.simplefilter("ignore")

def save(name, value):
    _save("spectrum/" + name, value)

rng = np.random.default_rng(7)
sr = 8000
t = np.arange(500) / sr
y = np.sin(2 * np.pi * (300 * t + 4000 * t**2)) + 0.05 * rng.normal(size=t.size)
y2 = np.stack([y[:360], rng.normal(size=360)])
save("y", y)
save("y2", y2)

# stft: name -> signal, options. The Blood test repeats this table.
STFT = {
    "default": (y, dict()),
    "mono": (y, dict(n_fft=64)),
    "stereo": (y2, dict(n_fft=64, hop_length=30)),
    "odd": (y2, dict(n_fft=75, hop_length=41)),
    "prime": (y2, dict(n_fft=106, hop_length=60)),
    "left": (y2, dict(n_fft=32, hop_length=17, center=False)),
    "win": (y2, dict(n_fft=64, win_length=41, hop_length=20, window="hamming")),
    "sparse": (y2, dict(n_fft=60, hop_length=90)),
}
for name, (x, kw) in STFT.items():
    save("stft_" + name, librosa.stft(x, **kw))
for mode in ("constant", "edge", "reflect", "symmetric", "linear_ramp"):
    save("pad_" + mode, librosa.stft(y2, n_fft=32, hop_length=24, pad_mode=mode))
    save("padbig_" + mode, librosa.stft(y2[..., :21], n_fft=32, pad_mode=mode))
    # With hops this long, Python reflects within the short tail it cuts off.
    save("padtail_" + mode, librosa.stft(y2[..., :200], n_fft=32, hop_length=40, pad_mode=mode))
ext = dict(maximum="maximum", mean="mean", median="median", minimum="minimum", linear_ramp="linear_ramp")
for mode in ext:
    save("np_" + mode, np.pad(y2[..., :9], [(0, 0), (4, 3)], mode=mode))

D = librosa.stft(y2, n_fft=64, hop_length=40)
save("istft_stereo", librosa.istft(D, hop_length=40))
save("istft_long", librosa.istft(D, hop_length=40, length=450))
save("istft_short", librosa.istft(D, hop_length=40, length=177))
save("istft_left", librosa.istft(librosa.stft(y2, n_fft=32, hop_length=17, center=False), hop_length=17, center=False, window="hamming"))
save("istft_left_long", librosa.istft(librosa.stft(y2, n_fft=32, hop_length=17, center=False), hop_length=17, center=False, length=390))
save("istft_odd", librosa.istft(librosa.stft(y2, n_fft=75, hop_length=41), hop_length=41, n_fft=75))
save("istft_win", librosa.istft(librosa.stft(y2, n_fft=64, win_length=41, hop_length=20, window="hamming"), hop_length=20, win_length=41, window="hamming"))
save("istft_crop", librosa.istft(D, hop_length=20, n_fft=50))
save("istft_grow", librosa.istft(D, hop_length=20, n_fft=80))
save("istft_few", librosa.istft(D[..., :2], hop_length=20))

for name, kw in {
    "default": dict(),
    "raw": dict(ref_power=0, clip=False),
    "fill": dict(fill_nan=True, ref_power=1e-2),
    "left": dict(center=False, ref_power=np.median, hop_length=17),
    "freqs": dict(reassign_times=False),
    "times": dict(reassign_frequencies=False, center=False),
    "win": dict(win_length=25, hop_length=20, window="hamming", pad_mode="reflect"),
}.items():
    f, tt, m = librosa.reassigned_spectrogram(y2, sr=sr, n_fft=32, **kw) if name == "win" else librosa.reassigned_spectrogram(y2[1], sr=sr, n_fft=32, **kw)
    save(f"re_{name}_f", f)
    save(f"re_{name}_t", tt)
    if name in ("default", "win"):
        save(f"re_{name}_m", m)
f, tt, m = librosa.reassigned_spectrogram(y2[0], sr=sr, n_fft=51, hop_length=20)
save("re_odd_f", f); save("re_odd_t", tt)

mag, phase = librosa.magphase(D[0, ::4], power=1.5)
save("mag", mag); save("phase", phase)
save("d", D)
save("pv_fast", librosa.phase_vocoder(D, rate=1.7))
save("pv_slow", librosa.phase_vocoder(D[0], rate=0.6, kind="cubic"))
save("pv_at", librosa.phase_vocoder(D[0], t_out=np.array([0, 0.5, 3.25, 2, 9.9])))
S = np.abs(D)
save("gl_zero", librosa.griffinlim(S, n_iter=5, hop_length=40, init=None))
save("gl_plain", librosa.griffinlim(S[1], n_iter=4, hop_length=40, init=None, momentum=0, length=360, pad_mode="reflect", window="hamming"))
save("gl_none", librosa.griffinlim(S[1], n_iter=0, hop_length=40, init=None))

P = S**2
save("db_default", librosa.power_to_db(P))
save("db_max", librosa.power_to_db(P, ref=np.max, top_db=30))
save("db_median", librosa.power_to_db(P, ref=np.median, amin=1e-3, top_db=None))
save("db_all", librosa.power_to_db(P, ref=np.mean, axes=None, top_db=25))
save("db_axis", librosa.power_to_db(P, ref=np.min, axes=(0, -1), top_db=20))
save("db_flat", librosa.power_to_db(P[0, 5], ref=-3.0, top_db=10))
save("adb_default", librosa.amplitude_to_db(-S))
save("adb_max", librosa.amplitude_to_db(S, ref=np.max, amin=1e-2, top_db=40))
save("db_power", librosa.db_to_power(librosa.power_to_db(P[0], top_db=None), ref=2.5))
save("db_amplitude", librosa.db_to_amplitude(librosa.amplitude_to_db(S[0], top_db=None), ref=-2.5))
freqs = librosa.fft_frequencies(sr=sr, n_fft=64)
save("freqs", freqs)
save("weighted", librosa.perceptual_weighting(P, freqs, ref=np.max))
save("weighted_c", librosa.perceptual_weighting(P, freqs, kind="C", top_db=None))

x = y2[:, :60]
save("fmt_default", librosa.fmt(x))
save("fmt_opts", librosa.fmt(x, t_min=0.8, over_sample=1.5, kind="linear", beta=0.2))
save("fmt_n", librosa.fmt(x, n_fmt=90, over_sample=2, kind="quadratic"))
save("fmt_axis", librosa.fmt(x.T, n_fmt=33, axis=0))
save("fmt_tiny", librosa.fmt(np.array([1.0, 3.0, 2.0]), kind="linear"))

save("pcen_default", librosa.pcen(S))
save("pcen_max", librosa.pcen(S[0], max_size=3, sr=sr, hop_length=50))
save("pcen_max_axis", librosa.pcen(S, max_size=4, max_axis=-2, b=0.3))
save("pcen_axis", librosa.pcen(S[0].T, axis=0, max_size=3, b=0.3))
save("pcen_log", librosa.pcen(S, power=0, gain=0.5, b=0.2))
save("pcen_nobias", librosa.pcen(S, bias=0, b=0.2))
out, zf = librosa.pcen(S[..., :4], b=0.2, return_zf=True)
save("pcen_head", out); save("pcen_zf", zf)
save("pcen_tail", librosa.pcen(S[..., 4:], b=0.2, zi=zf))
save("pcen_ref", librosa.pcen(S, S_ref=S[::-1], b=0.2, eps=1e-3))

long = np.sin(2 * np.pi * (200 * np.arange(3600) / sr + 150 * (np.arange(3600) / sr) ** 2))
save("long", long)
bands = dict(center_freqs=np.array([200.0, 330.0, 700.0]), sample_rates=np.array([1000.0, 2000.0, 4000.0]))
for name, kw in {
    "sos": dict(res_type="polyphase"),
    "ba": dict(res_type="polyphase", flayout="ba", ftype="butter", Q=8, passband_ripple=2, stopband_attenuation=20),
    "left": dict(res_type="scipy", center=False, hop_length=301, win_length=1001),
    "reflect": dict(res_type="soxr_hq", pad_mode="mean", hop_length=700),
}.items():
    save("iirt_" + name, librosa.iirt(long, sr=sr, **bands, **kw))
save("iirt_default", librosa.iirt(np.stack([long, long[::-1]]), sr=sr, hop_length=1700, tuning=0.2))

s, n = _spectrogram(y=y2, n_fft=64, hop_length=None, power=1.5)
save("spec", s)
