"""Fixtures for core/harmonic and core/interpolate: run with the Python librosa environment."""
import warnings
import numpy as np
import librosa
from fixture import save as _save

warnings.simplefilter("ignore")

def save(name, value):
    _save("harmonic/" + name, value)

rng = np.random.default_rng(5)
KINDS = ["linear", "nearest", "nearest-up", "zero", "previous", "next", "quadratic", "cubic"]
x = np.abs(rng.normal(size=(2, 9, 7)))
f = np.sort(rng.uniform(50, 1000, 9))
# Frequencies that vary with time and have gaps, repeated values and no fixed order.
fv = f[:, None] * (1 + 0.1 * rng.normal(size=(2, 9, 7)))
fx = fv.copy()
fx[0, 2, 1] = np.nan
fx[0, 4, 2] = fx[0, 5, 2]
fx[0, 6, 3] = np.inf
fx[1, 3:, 4] = np.nan
fx[1, :, 5] = np.nan
fx[1, :, 6] = 300
xx = x.copy()
xx[0, 1, 0] = np.nan
xx[0, 8, 6] = np.inf
target = np.array([30.0, 120, 333.3, f[4], 700, 999, 5000, np.nan])
tv = np.linspace(40, 1100, 5)[:, None] + 20 * np.arange(7)
z = x[0] + 1j * rng.normal(size=(9, 7))
zz = z.copy()
zz[3, 3] = 1 + 1j * np.nan
for name, value in dict(x=x, f=f, fv=fv, fx=fx, xx=xx, target=target, tv=tv, z=z, zz=zz).items():
    save(name, value)

FREQ = {
    "shared": (x, target, f, dict()),
    "nan": (xx, target, f, dict()),
    "varying": (x, target, fv, dict(fill_value=-1.0)),
    "messy": (xx, target, fx, dict(fill_value=-1.0)),
    "messy_pair": (xx, target, fx, dict(fill_value=(-1.0, 2.0))),
    "messy_beyond": (xx, target, fx, dict(fill_value="extrapolate")),
    "targets": (x, tv, f, dict()),
    "targets_deep": (x[0], np.stack([tv, tv + 50, tv - 70]), fv[0], dict()),
    "one_column": (x[0, :, :1], tv, fv[0], dict()),
    "first": (x[0], target, f, dict(axis=0)),
    "falling": (x, target, f[::-1], dict()),
}
for name, (a, to, at, kw) in FREQ.items():
    save("freq_" + name, librosa.interp_frequency(a, target_freqs=to, freqs=at, **kw))
for kind in KINDS:
    save("kind_" + kind, np.stack([
        librosa.interp_frequency(x, target_freqs=target, freqs=f, kind=kind, fill_value=3.0),
        librosa.interp_frequency(x, target_freqs=target, freqs=fx, kind=kind, fill_value=3.0),
        librosa.interp_frequency(x, target_freqs=target, freqs=fx, kind=kind, fill_value="extrapolate"),
    ]))
save("freq_z", librosa.interp_frequency(z, target_freqs=target, freqs=f, fill_value=2.0))
save("freq_zz", librosa.interp_frequency(zz, target_freqs=target, freqs=fx[0], fill_value=2.0))
save("freq_zt", librosa.interp_frequency(zz, target_freqs=tv, freqs=f, kind="nearest", fill_value="extrapolate"))

when = np.array([-0.1, 0, 0.013, 0.05, 0.1, 0.2])
save("when", when)
save("time_default", librosa.interp_time(x, target_times=when))
save("time_rate", librosa.interp_time(x, target_times=when, sr=8000, hop_length=100, fill_value=1.5))
save("time_axis", librosa.interp_time(x, target_times=when, times=np.linspace(0, 0.15, 9), axis=1, kind="cubic"))
wobbly = np.arange(7) * 0.02 + 0.01 * rng.normal(size=(9, 7))
save("wobbly", wobbly)
save("time_varying", librosa.interp_time(x, target_times=when, times=np.stack([wobbly, wobbly])))
save("time_z", librosa.interp_time(z, target_times=when, sr=8000))

harm = [0.5, 1, 2, 3.1]
save("harm_shared", librosa.interp_harmonics(x, freqs=f, harmonics=harm))
save("harm_first", librosa.interp_harmonics(x[0], freqs=f, harmonics=harm, axis=0, kind="cubic", fill_value=np.nan))
save("harm_varying", librosa.interp_harmonics(x, freqs=fv, harmonics=harm))
save("harm_varying_kind", librosa.interp_harmonics(x, freqs=fv, harmonics=harm, kind="quadratic", fill_value=-2, axis=1))
save("harm_last", librosa.interp_harmonics(x.transpose(0, 2, 1), freqs=f, harmonics=harm, axis=-1))
tempo = librosa.tempo_frequencies(9, sr=8000)
save("tempo", tempo)
save("harm_tempo", librosa.interp_harmonics(x, freqs=tempo, harmonics=harm))

S = np.abs(librosa.stft(librosa.chirp(fmin=300, fmax=1500, sr=8000, duration=0.2), n_fft=64))
bins = librosa.fft_frequencies(sr=8000, n_fft=64)
save("s", S); save("bins", bins)
save("sal_default", librosa.salience(S, freqs=bins, harmonics=harm))
save("sal_weights", librosa.salience(x, freqs=fv, harmonics=harm, weights=[1, 0.5, 0.33, 0.25], fill_value=0))
save("sal_all", librosa.salience(x, freqs=f, harmonics=harm, filter_peaks=False, kind="quadratic"))
save("sal_max", librosa.salience(S, freqs=bins, harmonics=harm, aggregate=np.max, fill_value=0))
save("sal_last", librosa.salience(x, freqs=np.arange(1.0, 8), harmonics=harm, axis=-1))

f0 = np.array([[100, 210.0, np.nan, 300, 80, 55, 400], [90, 90, 150, 1e4, 0, 200, 333]])
save("f0", f0)
save("f0_shared", librosa.f0_harmonics(x, f0=f0, freqs=f, harmonics=harm))
save("f0_varying", librosa.f0_harmonics(x, f0=f0, freqs=fv, harmonics=harm, kind="nearest", fill_value=-3))
save("f0_one", librosa.f0_harmonics(x, f0=f0[0], freqs=f, harmonics=harm))
save("f0_first", librosa.f0_harmonics(x[0], f0=f0[0], freqs=f, harmonics=harm, axis=0))
