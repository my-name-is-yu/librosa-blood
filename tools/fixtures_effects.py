"""Fixtures for librosa.decompose and librosa.effects: run with the Python librosa environment."""
import warnings
import numpy as np
import scipy.sparse
import librosa
from fixture import save as _save

warnings.simplefilter("ignore")


def save(name, value):
    _save("effects/" + name, value)


rng = np.random.default_rng(11)
D = librosa.decompose
E = librosa.effects


def pair(name, values):
    save(name + "_0", values[0])
    save(name + "_1", values[1])


# decompose
X = np.abs(rng.normal(size=(9, 3)) @ rng.normal(size=(3, 14))) + 0.05
X3 = np.abs(rng.normal(size=(2, 5, 9))) + 0.05
C0 = np.abs(rng.normal(size=(9, 4))) + 0.01
A0 = np.abs(rng.normal(size=(4, 14))) + 0.01
C3 = np.abs(rng.normal(size=(2, 5, 3))) + 0.01
for n, v in dict(x=X, x3=X3, c0=C0, a0=A0, c3=C3).items():
    save("dec_" + n, v)
pair("dec_default", D.decompose(X, n_components=4, random_state=0))
pair("dec_sort", D.decompose(X, n_components=4, random_state=0, sort=True))
pair("dec_init", D.decompose(X, components=C0))
pair("dec_both", D.decompose(X, components=C0, activations=A0, alpha_W=0.01, l1_ratio=0.5, tol=1e-3))
pair("dec_fixed", D.decompose(X, components=C0, fit=False))
pair("dec_fixed_mu", D.decompose(X, components=C0, fit=False, solver="mu", alpha_W=0.02, l1_ratio=0.3))
pair("dec_fixed_kl", D.decompose(X, components=C0, fit=False, solver="mu", beta_loss="kullback-leibler"))
pair("dec_multi", D.decompose(X3, n_components=3, random_state=0))
pair("dec_multi_flat", D.decompose(X3, components=C3[0], fit=False))
pair("dec_multi_full", D.decompose(X3, components=C3))
pair("dec_vector", D.decompose(X[0], n_components=1, random_state=0))
BETAS = {"frobenius": 2, "kullback-leibler": 1, "itakura-saito": 0, "half": 0.5, "mid": 1.5, "three": 3.0, "minus": -1.0}
for k, (name, beta) in enumerate(BETAS.items()):
    pair(f"dec_mu{k}", D.decompose(X, components=C0, activations=A0, solver="mu", beta_loss=beta))
    pair(f"dec_pen{k}", D.decompose(X, components=C0, activations=A0, solver="mu", beta_loss=beta, tol=0,
                                    max_iter=13, alpha_W=0.01, alpha_H=0.03, l1_ratio=0.4))

P = np.abs(rng.normal(size=(65, 6))) * np.linspace(1, 0.1, 65)[:, None]
save("pit_s", P)
kw = dict(sr=4000, n_pitches=12, fmin="C3", n_residual=3, max_iter=30)
pair("pit_default", D.pitch_nmf(P, **kw))
pair("pit_fixed", D.pitch_nmf(P, fit=False, **kw))
pair("pit_kl", D.pitch_nmf(P, beta_loss="kullback-leibler", window="hann", offset=1e-3, norm=1, intervals="ji5",
                           tol=1e-2, **kw))
pair("pit_cd", D.pitch_nmf(P, solver="cd", harmonics=[1, 2, 3], harmonic_weights=[1, 0.5, 0.2], **kw))
F = np.linspace(20, 1900, 65)
save("pit_freqs", F)
pair("pit_freq", D.pitch_nmf(P, freq_in=F, n_fft=4096, residual=np.ones(65), tuning=0.2, **kw))
pair("pit_multi", D.pitch_nmf(np.stack([P, P[::-1]]), **kw))

# hpss of spectrograms
S = np.abs(rng.normal(size=(2, 12, 17))) ** 2
S[:, 3:5, 2:9] = 0
save("hp_s", S)
Z = S * np.exp(1j * rng.uniform(-3, 3, size=S.shape))
save("hp_z", Z)
HPSS = {
    "default": dict(),
    "small": dict(kernel_size=(5, 4), power=1.0),
    "margin": dict(kernel_size=7, margin=3.0),
    "margins": dict(kernel_size=(3, 9), margin=(1.0, 5.0), power=2.5),
    "hard": dict(kernel_size=5, power=np.inf),
    "hard_margin": dict(kernel_size=5, power=np.inf, margin=(2.0, 1.0)),
    "mask": dict(kernel_size=5, mask=True),
}
for n, k in HPSS.items():
    pair("hp_" + n, D.hpss(S, **k))
    if n in ("small", "mask"):
        pair("hpz_" + n, [np.asarray(v, dtype=complex) for v in D.hpss(Z, **k)])

# nn_filter
N = rng.normal(size=(2, 4, 30))
save("nn_x", N)
AGG = dict(mean=np.mean, average=np.average, median=np.median, max=np.max, min=np.min, sum=np.sum, std=np.std)
R = librosa.segment.recurrence_matrix(N, mode="affinity", k=5, width=2)
R[:, 3] = 0
save("nn_r", R)
for n, f in AGG.items():
    save("nn_" + n, D.nn_filter(N, rec=R, aggregate=f))
save("nn_compute", D.nn_filter(N))
save("nn_options", D.nn_filter(N, mode="affinity", metric="cosine", k=4, mutual=True, bandwidth="gmean_k", self=True, aggregate=np.average))
save("nn_axis", D.nn_filter(N.transpose(2, 0, 1), axis=0, k=3, aggregate=np.median))
save("nn_middle", D.nn_filter(N.swapaxes(1, 2), axis=1, k=3))
M = scipy.sparse.csr_array(R)
M.data[::4] = 0
save("nn_stored", D.nn_filter(N, rec=M))
NZ = N + 1j * N[::-1]
save("nn_z", NZ)
save("nn_z_average", D.nn_filter(NZ, rec=R, aggregate=np.average))

# Signals
sr = 8000
t = np.arange(640) / sr
y = np.sin(2 * np.pi * (300 * t + 7000 * t**2)) + 0.05 * rng.normal(size=t.size)
y[500:504] += 3
y2 = np.stack([y, rng.normal(size=y.size)])
save("y", y)
save("y2", y2)
w = dict(n_fft=256)
odd = dict(n_fft=255, hop_length=50, win_length=201, window="hamming", pad_mode="reflect")
pair("fx_hpss", E.hpss(y2, kernel_size=(9, 15), margin=(1.0, 2.0), **odd))
pair("fx_hpss_mask", E.hpss(y, mask=True, power=1.0, **w))
# SciPy reads zeros where a kernel is at least 8 times as long as an axis of 2 frames, so keep more frames.
pair("fx_hpss_default", E.hpss(y, hop_length=100))
pair("fx_hpss_left", E.hpss(y, center=False, **w))
for k, rate in enumerate((0.7, 1.0, 1.9)):
    save(f"fx_stretch{k}", E.time_stretch(y2, rate=rate, **w))
save("fx_stretch_odd", E.time_stretch(y2, rate=1.3, **odd))
save("fx_shift_up", E.pitch_shift(y2, sr=sr, n_steps=4, res_type="fft", **w))
save("fx_shift_down", E.pitch_shift(y2, sr=sr, n_steps=-3.5, bins_per_octave=24, scale=True, res_type="fft", **odd))
# Below the band where the port's resampling filter differs from soxr's.
low = np.sin(2 * np.pi * (300 * t + 7000 * t**2)) * np.hanning(t.size)
save("low", low)
save("fx_shift_soxr", E.pitch_shift(low, sr=sr, n_steps=2, **w))
for k, kw in enumerate((
    dict(), dict(rate=7.3, depth=1.0, phase=1.0), dict(mode="triangle", depth=0.8, phase=-2.0),
    dict(mode="square", depth=0.3, rate=21.7, phase=4.0),
)):
    save(f"fx_tremolo{k}", E.tremolo(y2[:, :400], sr=sr, **kw))
for k, kw in enumerate((
    dict(**w), dict(rate=11.0, depth=1.5, mode="triangle", phase=0.4, kind="cubic", **odd),
    dict(depth=2.0, phase=2.0, kind="nearest", n_fft=128, win_length=100), dict(rate=30.0, center=False, **w),
)):
    save(f"fx_vibrato{k}", E.vibrato(y2, sr=sr, **kw))
save("fx_vibrato_default", E.vibrato(y, sr=sr))

# remix
cuts = [(100, 200), (520, 640), (333, 333), (5, 90), (560, 2000), (80, 20), (1700, 1800)]
save("rm_aligned", E.remix(y2, cuts))
save("rm_mono", E.remix(y, cuts))
save("rm_raw", E.remix(y2, cuts, align_zeros=False))

# trim and split: name -> signal, options. The Blood test repeats this table.
g = y2 * np.array([[1.0], [0.3]])
g[:, :150] *= 1e-4
g[0, 300:430] = 0
g[1, 280:460] *= 1e-3
g[:, 570:] = 0
save("tr_y", g)
g3 = np.stack([g, g[::-1] * 0.01, np.roll(g, 60, axis=-1)])
save("tr_y3", g3)
f = dict(frame_length=64, hop_length=16)
TRIM = {
    "default": (g, dict()),
    "short": (g, dict(**f)),
    "mono": (g[0], dict(top_db=30, frame_length=65, hop_length=20)),
    "ref": (g, dict(ref=0.2, top_db=6, **f)),
    "median": (g3, dict(ref=np.median, top_db=10, aggregate=np.median, **f)),
    "mean": (g3, dict(ref=np.mean, top_db=25, aggregate=np.mean, **f)),
    "min": (g3, dict(top_db=70, aggregate=np.min, **f)),
    "none": (g, dict(ref=1e6, **f)),
    "negative": (g, dict(ref=0.1, top_db=-3, **f)),
}
for n, (x, k) in TRIM.items():
    yt, idx = E.trim(x, **k)
    if n in ("short", "mono"):
        save("tr_" + n, yt)
    save("tr_" + n + "_index", idx)
    save("sp_" + n, E.split(x, **k))

# pre- and de-emphasis
for n, fx in dict(pre=E.preemphasis, de=E.deemphasis).items():
    pair(f"{n}_default", fx(y2[:, :300], return_zf=True))
    pair(f"{n}_coef", fx(y2[:, :40], coef=0.5, zi=np.array([[0.3], [-2.0]]), return_zf=True))
    pair(f"{n}_scalar", fx(y[:40], coef=1.0, zi=[0.7], return_zf=True))

# Complex neighbours under every aggregate, and weights of both signs.
for n in ("median", "max", "min", "std"):
    save("nn_z_" + n, np.asarray(D.nn_filter(NZ, rec=R, aggregate=AGG[n]), dtype=complex))
signed = np.where(rng.random((30, 30)) > 0.8, rng.normal(size=(30, 30)), 0)
save("nn_signed_r", signed)
save("nn_signed", D.nn_filter(N, rec=signed, aggregate=np.average))
# Kernels longer than the axes, of even and odd size.
pair("hp_long", D.hpss(S, kernel_size=(19, 40), power=3.0))
# Rates that leave a single frame, and signals much shorter than a frame.
for k, (rate, n) in enumerate(((3000.0, 640), (0.25, 5), (0.5, 1))):
    save(f"fx_stretch_edge{k}", E.time_stretch(y[:n], rate=rate, n_fft=64))
