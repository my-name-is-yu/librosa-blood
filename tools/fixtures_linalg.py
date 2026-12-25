"""Fixtures for linalg/, util/nnls and util/interp: run with the Python librosa environment."""
import itertools
import warnings

import librosa
import numpy as np
import scipy.interpolate
import scipy.linalg
import scipy.optimize
from librosa.util._interp import _interp1d
from sklearn.decomposition import NMF

from fixture import save

warnings.simplefilter("ignore")
rng = np.random.default_rng(1)


def put(name, value):
    save("linalg/" + name, value)


# Products and solvers
a = rng.normal(size=(9, 7))
b = rng.normal(size=(7, 11))
put("prod_a", a)
put("prod_b", b)
put("prod_ab", a @ b)
put("prod_ata", a.T @ a)
sq = rng.normal(size=(12, 12))
sq[0, 0] = 0.0
rhs = rng.normal(size=(12, 3))
put("solve_a", sq)
put("solve_b", rhs)
put("solve_x", np.linalg.solve(sq, rhs))
put("solve_x1", np.linalg.solve(sq, rhs[:, 0]))
put("solve_inv", np.linalg.inv(sq))
spd = sq @ sq.T + 0.1 * np.eye(12)
put("spd", spd)
put("spd_chol", np.linalg.cholesky(spd))
put("spd_x", np.linalg.solve(spd, rhs[:, 0]))
c, r, tb = rng.normal(size=9), rng.normal(size=9), rng.normal(size=9)
c[0] = 6.0
put("toep_c", c)
put("toep_r", r)
put("toep_b", tb)
put("toep_x", scipy.linalg.solve_toeplitz((c, r), tb))
sig = rng.normal(size=200)
ac = np.correlate(sig, sig, "full")[199:208]
lpc = scipy.linalg.solve_toeplitz(ac[:-1], -ac[1:])
put("lev_r", ac)
put("lev_a", np.r_[1.0, lpc])
put("lev_err", np.array([ac[0] + lpc @ ac[1:]]))

# SVD, pseudo-inverse and least squares: tall, wide and rank deficient
low = rng.normal(size=(20, 4)) @ rng.normal(size=(4, 13))
graded = np.linalg.qr(rng.normal(size=(15, 8)))[0] * 10.0 ** -np.arange(8) @ np.linalg.qr(rng.normal(size=(8, 8)))[0]
for name, m in {"tall": rng.normal(size=(30, 12)), "wide": rng.normal(size=(8, 25)), "low": low, "graded": graded}.items():
    put(f"svd_{name}", m)
    put(f"svd_{name}_s", np.linalg.svd(m, compute_uv=False))
    y = rng.normal(size=(m.shape[0], 2))
    put(f"lstsq_{name}_b", y)
    x, res, rank, _ = np.linalg.lstsq(m, y, rcond=None)
    put(f"lstsq_{name}_x", x)
    put(f"lstsq_{name}_res", res)
    put(f"lstsq_{name}_rank", np.array([rank]))
    put(f"pinv_{name}", np.linalg.pinv(m, rtol=max(m.shape) * np.finfo(float).eps))

freq = librosa.fft_frequencies(sr=22050, n_fft=64)
S = np.abs(rng.normal(size=(33, 5)))
put("poly_x", freq)
put("poly_y", S)
for order in (0, 1, 3):
    put(f"poly_{order}", np.polyfit(freq, S, order))
    put(f"poly_feature_{order}", librosa.feature.poly_features(S=S, sr=22050, n_fft=64, order=order))

# Symmetric eigenproblems
sym = rng.normal(size=(40, 40))
sym = sym + sym.T
put("eigh_a", sym)
put("eigh_w", np.linalg.eigvalsh(sym))
aff = np.zeros((60, 60))
for lo, hi in ((0, 20), (20, 45), (45, 60)):  # three disconnected paths
    for i in range(lo, hi - 1):
        aff[i, i + 1] = aff[i + 1, i] = rng.uniform(0.2, 1)
deg = aff.sum(axis=1)
lap = np.diag(deg) - aff
put("lap_a", lap)
put("lap_w", np.linalg.eigvalsh(lap))

# L-BFGS-B
rosen_lo, rosen_hi = np.array([-2.0, -np.inf, 0.2, -np.inf, 1.1]), np.array([0.5, 3.0, np.inf, np.inf, 1.1])
x0 = np.array([-1.2, 1.0, -1.2, 1.0, 1.0])
put("bfgs_x0", x0)
put("bfgs_lo", rosen_lo)
put("bfgs_hi", rosen_hi)


def rosen(x):
    return scipy.optimize.rosen(x), scipy.optimize.rosen_der(x)


for bounded, (m, its) in itertools.product((0, 1), ((10, 1), (10, 3), (10, 8), (3, 12), (2, 15000), (10, 15000))):
    bounds = list(zip(rosen_lo, rosen_hi)) if bounded else None
    x, f, d = scipy.optimize.fmin_l_bfgs_b(rosen, x0, bounds=bounds, m=m, maxiter=its)
    put(f"bfgs_{bounded}_{m}_{its}", np.r_[x, f, d["nit"], d["funcalls"], d["warnflag"]])

# Non-negative least squares
for name, (m, n) in {"tall": (40, 16), "wide": (12, 30), "one": (5, 1)}.items():
    A = np.abs(rng.normal(size=(m, n)))
    y = A @ np.maximum(rng.normal(size=n), 0) + rng.normal(size=m)
    put(f"nnls_{name}_a", A)
    put(f"nnls_{name}_b", y)
    x, rn = scipy.optimize.nnls(A, y)
    put(f"nnls_{name}_x", x)
    put(f"nnls_{name}_r", np.array([rn]))
mel = librosa.filters.mel(sr=8000, n_fft=128, n_mels=16, norm=None, dtype=np.float64)
spec = np.abs(rng.normal(size=(2, 65, 6)))
spec[:, ::3] *= 10
put("unnls_a", mel)
put("unnls_b", mel @ spec)
put("unnls_x", librosa.util.nnls(mel, mel @ spec))
put("unnls_x3", librosa.util.nnls(mel, (mel @ spec)[0], m=4, maxiter=3))
put("unnls_x1", librosa.util.nnls(mel, (mel @ spec)[0, :, 0]))
# More columns than fit one block of 2**18 bytes, with a small basis.
tiny_a, tiny_b = np.abs(rng.normal(size=(2, 2))), np.tile(np.abs(rng.normal(size=(2, 41))), 400)
put("blocks_a", tiny_a)
put("blocks_b41", tiny_b[:, :41])
put("blocks_x41", librosa.util.nnls(tiny_a, tiny_b)[:, -41:])

# NMF
X = np.abs(rng.normal(size=(12, 5)) @ rng.normal(size=(5, 9))) + 0.05
W0, H0 = np.abs(rng.normal(size=(12, 4))), np.abs(rng.normal(size=(4, 9)))
put("nmf_x", X)
put("nmf_w0", W0)
put("nmf_h0", H0)
# These sizes keep scikit-learn's randomised SVD exact.
runs = {
    "custom": dict(init="custom"),
    "loose": dict(init="custom", tol=1e-2, max_iter=30),
    "penalty": dict(init="custom", alpha_W=0.01, alpha_H=0.02, l1_ratio=0.3),
    "auto": dict(),
    "nndsvd": dict(init="nndsvd"),
}
for name, kw in runs.items():
    model = NMF(n_components=4, random_state=0, **kw)
    start = dict(W=W0.copy(), H=H0.copy()) if kw.get("init") == "custom" else {}
    W = model.fit_transform(X, **start)
    put(f"nmf_{name}_w", W)
    put(f"nmf_{name}_h", model.components_)
    put(f"nmf_{name}_info", np.array([model.n_iter_, model.reconstruction_err_]))
    if name == "auto":
        put("nmf_transform", model.transform(X))

# Splines
sx = np.sort(rng.uniform(0, 10, size=9))
sy = rng.normal(size=(9, 2))
sq_new = np.linspace(-1, 11, 37)
put("spline_x", sx)
put("spline_y", sy)
put("spline_q", sq_new)
for k in range(4):
    put(f"spline_{k}", scipy.interpolate.make_interp_spline(sx, sy, k=k)(sq_new))
put("spline_natural", scipy.interpolate.CubicSpline(sx, sy, bc_type="natural")(sq_new))
put("spline_natural2", scipy.interpolate.CubicSpline(sx[:2], sy[:2], bc_type="natural")(sx[:2].mean()))

# interp1d
ix = np.array([0.5, 1.0, 1.5, 3.0, 4.0, 7.0])
iy = rng.normal(size=(2, 6, 3))
iq = np.array([[0.5, 0.75, 1.25, 2.0], [3.5, 7.0, 6.9, 1.0]])
oob = np.array([0.0, 0.5, 2.25, np.nan, 7.0, 8.0])
put("interp_x", ix)
put("interp_y", iy)
put("interp_q", iq)
put("interp_oob", oob)
kinds = ("linear", "nearest", "nearest-up", "zero", "previous", "next", "quadratic", "cubic")
for kind in kinds:
    k = kind.replace("-", "_")
    put(f"interp_{k}_in", _interp1d(ix, iy, iq, axis=1, kind=kind))
    put(f"interp_{k}_nan", _interp1d(ix, iy, oob, axis=1, kind=kind, bounds_error=False))
    put(f"interp_{k}_pair", _interp1d(ix, iy, oob, axis=1, kind=kind, bounds_error=False, fill_value=(-1.0, 2.0)))
    put(f"interp_{k}_ext", _interp1d(ix, iy, oob, axis=1, kind=kind, fill_value="extrapolate"))
    cy = iy[..., 0] + 1j * iy[..., 1]
    put(f"interp_{k}_complex", _interp1d(ix, cy, oob, kind=kind, bounds_error=False, fill_value=3.0))
perm = np.array([3, 0, 5, 1, 4, 2])
put("interp_perm", perm)
put("interp_dup_x", np.array([0.0, 1.0, 1.0, 2.0, np.inf]))
put("interp_dup_y", np.array([1.0, 2.0, 5.0, np.inf, 3.0]))
dup_q = np.array([0.5, 1.0, 1.5, 2.0, 5.0, np.inf])
put("interp_dup_q", dup_q)
for kind in kinds[:6]:
    out = _interp1d([0.0, 1.0, 1.0, 2.0, np.inf], [1.0, 2.0, 5.0, np.inf, 3.0], dup_q, kind=kind)
    put(f"interp_dup_{kind.replace('-', '_')}", out)
put("interp_arrays", _interp1d(ix, iy, oob, axis=1, bounds_error=False, fill_value=[iy[:, :1], iy[:1, :1, :1]]))
put("interp_single", _interp1d([2.0], [[5.0], [6.0]], [1.0, 2.0, 3.0], fill_value="extrapolate"))

# A larger bounded problem for L-BFGS-B
root = rng.normal(size=(24, 24))
box_q, box_c = root @ root.T + 0.01 * np.eye(24), 3 * rng.normal(size=24)
box_lo = np.where(rng.random(24) < 0.6, -rng.random(24), -np.inf)
box_hi = np.where(rng.random(24) < 0.5, rng.random(24), np.inf)
for name, v in (("q", box_q), ("c", box_c), ("lo", box_lo), ("hi", box_hi)):
    put(f"box_{name}", v)


def quartic(x):
    return 0.5 * x @ box_q @ x + box_c @ x + 0.1 * np.sum(x**4), box_q @ x + box_c + 0.4 * x**3


for m in (1, 5, 30):
    x, f, d = scipy.optimize.fmin_l_bfgs_b(quartic, np.zeros(24), bounds=list(zip(box_lo, box_hi)), m=m)
    put(f"box_x_{m}", x)
    put(f"box_info_{m}", np.array([f, d["nit"], d["funcalls"]]))
