"""Fixtures for util/: run with the Python librosa environment."""
import warnings

import numpy as np
import scipy.sparse
from librosa import util

from fixture import save as save_path

warnings.simplefilter("ignore")
rng = np.random.default_rng(20)


def save(name, value):
    save_path("util/" + name, value)


x1 = rng.normal(size=40)
x3 = rng.normal(size=(2, 5, 9))
z3 = rng.normal(size=(2, 5, 9)) + 1j * rng.normal(size=(2, 5, 9))
save("x1", x1)
save("x3", x3)
save("z3", z3)

# numeric.blood
for q in (0, 12.5, 50, 77, 100):
    save(f"percentile_{q}", np.percentile(x1, q))
save("median_axis1", np.median(x3, axis=1))
save("cumsum", np.cumsum(x1))
save("diff", np.diff(x1))
save("argsort", np.argsort(x1))
save("linspace", np.linspace(-1.5, 7, 13))
save("linspace_open", np.linspace(-1.5, 7, 13, endpoint=False))
save("logspace", np.logspace(-2, 3, 9))
save("logspace_2", np.logspace(5, 10, 6, base=2))
hx = np.concatenate([np.round(x1, 1), [-1.0, 0.5, 1.0]])
save("hist_x", hx)
save("hist_edges", np.array([-1.0, -0.3, 0.5, 0.5, 1.0]))
save("hist", np.histogram(hx, np.array([-1.0, -0.3, 0.5, 0.5, 1.0]))[0])
counts, edges = np.histogram(hx, 7)
save("hist_uniform", counts)
save("hist_uniform_edges", edges)

# shape.blood
for mode in ("constant", "edge", "reflect", "symmetric", "wrap"):
    kw = {"constant_values": 2.5} if mode == "constant" else {}
    save(f"pad_{mode}", np.pad(x3, [(0, 0), (0, 0), (3, 4)], mode=mode, **kw))
    save(f"pad_long_{mode}", np.pad(x3, [(0, 0), (13, 22), (0, 0)], mode=mode, **kw))
    save(f"pad_one_{mode}", np.pad(np.array([3.0]), (2, 3), mode=mode, **kw))
save("pad_z", np.pad(z3, [(0, 0), (0, 0), (3, 4)], mode="reflect"))
save("pad_center", util.pad_center(x3, size=14))
save("pad_center_axis1", util.pad_center(x3, size=8, axis=1, mode="edge"))
save("fix_length_short", util.fix_length(x3, size=6))
save("fix_length_long", util.fix_length(x3, size=12, mode="edge"))
save("fix_length_axis0", util.fix_length(x3, size=1, axis=0))
save("fix_length_z", util.fix_length(z3, size=4))
save("frame_1d", util.frame(x1, frame_length=7, hop_length=3))
save("frame_1d_axis0", util.frame(x1, frame_length=7, hop_length=3, axis=0))
for axis in (-3, -2, -1, 0, 1, 2):
    save(f"frame_3d_{axis}", util.frame(x3, frame_length=2, hop_length=3 if axis in (-1, 2) else 1, axis=axis))
save("expand_to", util.expand_to(x3[0], ndim=4, axes=(-2, 0)))
for axis in (0, 1, 2, -1):
    save(f"stack_{axis}", util.stack([x3[0], x3[1], x3[0] + 1], axis=axis))
save("stack_z", util.stack([z3[0], z3[1]], axis=-1))

# normalize.blood
s = x3.copy()
s[0, :, 2] = 0
s[1, 3, :] = 0
s[1, 1, :] *= 1e-3
zs = z3.copy()
zs[0, :, 2] = 0
save("norm_x", s)
save("norm_z", zs)
for name, norm in (("inf", np.inf), ("neginf", -np.inf), ("zero", 0), ("l1", 1), ("l2", 2), ("l3", 3.5)):
    for axis in (None, 0, 1, -1):
        for fill in (None, False, True):
            if norm == 0 and fill:
                continue
            if name in ("l3", "neginf") and axis == 0:
                continue
            save(f"norm_{name}_{axis}_{fill}", util.normalize(s, norm=norm, axis=axis, fill=fill, threshold=0.05))
    save(f"norm_{name}_default", util.normalize(s, norm=norm))
    save(f"norm_z_{name}", util.normalize(zs, norm=norm, axis=1, fill=None if norm == 0 else True))

# peaks.blood
t = np.round(rng.normal(size=(3, 12, 10)), 0)
save("ties", t)
for axis in (0, 1, -1):
    save(f"localmax_{axis}", util.localmax(t, axis=axis))
    save(f"localmin_{axis}", util.localmin(t, axis=axis))
p = np.round(np.abs(rng.normal(size=(2, 150))), 1)
save("peaks_x", p)
settings = [(3, 1, 5, 1, 0.2, 4), (0, 1, 0, 1, 0, 0), (2.5, 3.2, 6, 7, 0.5, 1.5), (300, 300, 300, 300, 0.1, 300),
            (1, 2, 10, 10, 0.0, 7)]
save("peaks_settings", np.array(settings))
for i, (a, b, c, d, delta, wait) in enumerate(settings):
    for method in ("greedy", "dp_count", "dp_value"):
        kw = dict(pre_max=a, post_max=b, pre_avg=c, post_avg=d, delta=delta, wait=wait, method=method)
        save(f"peaks_{method}_{i}", util.peak_pick(p[0], **kw))
        save(f"peaks_dense_{method}_{i}", util.peak_pick(p, sparse=False, **kw))
save("peaks_dense_axis0", util.peak_pick(p.T, pre_max=3, post_max=1, pre_avg=5, post_avg=1, delta=0.2, wait=4,
                                         sparse=False, axis=0))

# sync.blood
frames = np.array([7, 3, 3, 11, 0, 5])
for i, (lo, hi, pad) in enumerate([(0, None, True), (2, 6, True), (2, 6, False), (None, 9, True), (None, None, False)]):
    save(f"fix_frames_{i}", util.fix_frames(frames, x_min=lo, x_max=hi, pad=pad))
aggregates = dict(mean=np.mean, median=np.median, max=np.max, min=np.min, sum=np.sum, std=np.std)
for name, f in aggregates.items():
    save(f"sync_{name}", util.sync(x3, [2, 6], aggregate=f))
    save(f"sync_{name}_axis1", util.sync(x3, [1, 2, 4], aggregate=f, axis=1, pad=False))
    save(f"sync_{name}_z", util.sync(z3, [2, 6], aggregate=f))
    save(f"sync_{name}_slices", util.sync(x3, [slice(0, 7, 2), slice(3, 20)], aggregate=f))

# sparse.blood
m = rng.normal(size=(6, 30)) ** 3
m[2] = 0
save("sparse_x", m)
mz = m + 1j * rng.normal(size=(6, 30)) ** 3
save("sparse_z", mz)
for q in (0.0, 0.01, 0.2, 0.9):
    save(f"sparsify_{q}", util.sparsify_rows(m, quantile=q).toarray())
    save(f"sparsify_z_{q}", util.sparsify_rows(mz, quantile=q).toarray())
save("sparsify_1d", util.sparsify_rows(x1, quantile=0.1).toarray())
b = rng.normal(size=(2, 30, 4))
save("sparse_b", b)
save("sparse_product", util.sparsify_rows(m, quantile=0.2).toarray() @ b)
save("sparse_product_z", util.sparsify_rows(mz, quantile=0.2).toarray() @ (b + 1j * b[::-1]))
for factor in (1, -1, 3):
    for axis in (0, -1):
        save(f"shear_{factor}_{axis}", util.shear(x3[0], factor=factor, axis=axis))
        save(f"shear_sparse_{factor}_{axis}",
             util.shear(scipy.sparse.csr_array(m), factor=factor, axis=axis).toarray())

# elementwise.blood
raw = rng.integers(0, 256, size=64, dtype=np.uint8)
save("buf", raw)
for n in (1, 2, 4, 8):
    save(f"buf_{n}", util.buf_to_float(raw.tobytes(), n_bytes=n, dtype=np.float64))
a, r = np.abs(x3), np.abs(x3[::-1]) * 1.5
a[0, 0, :3] = 0
r[0, 0, :2] = 0
a[1, 1, 1], r[1, 1, 1] = 1e200, 1e199
save("mask_x", a)
save("mask_ref", r)
for power in (1, 2, 0.5, np.inf):
    for split in (False, True):
        save(f"mask_{power}_{split}", util.softmask(a, r, power=power, split_zeros=split))
for i, (shape, radius) in enumerate([((8, 8), 0.25), ((8, 13), 0.25), ((13, 8), 0.31), ((6, 6), 0.0)]):
    band = np.ones(shape)
    util.fill_off_diagonal(band, radius=radius, value=-2)
    save(f"band_{i}", band)
for axis in (0, 1, -1):
    save(f"cyclic_{axis}", util.cyclic_gradient(x3, axis=axis))
    save(f"cyclic2_{axis}", util.cyclic_gradient(x3, axis=axis, edge_order=2))
    save(f"count_unique_{axis}", util.count_unique(t, axis=axis))
    save(f"is_unique_{axis}", util.is_unique(t, axis=axis))
save("abs2", util.abs2(z3))
save("phasor", util.phasor(x3))
save("phasor_mag", util.phasor(x3, mag=np.arange(5.0)[:, None]))
order = np.eye(9)[rng.permutation(9)] + 0.1 * rng.random((9, 9))
save("axis_x", order)
for axis in (0, 1):
    out, idx = util.axis_sort(order, axis=axis, index=True)
    save(f"axis_sort_{axis}", out)
    save(f"axis_sort_index_{axis}", idx)
save("axis_sort_mean", util.axis_sort(order, axis=1, value=np.mean))

# matching.blood: coarse grids make equal scores common, and hundreds of targets make numba's
# iteration order differ from index order.
for i, (n, m, span, longest) in enumerate(
    [(40, 6, 30, 8), (80, 15, 40, 6), (120, 150, 60, 9), (150, 400, 90, 5), (60, 300, 40, 40)]):
    for name, k in (("from", n), ("to", m)):
        start = rng.integers(0, span, size=k)
        iv = np.stack([start, start + rng.integers(0, longest, size=k)], axis=1).astype(float)
        save(f"match_{name}_{i}", iv)
        if name == "from":
            source = iv
    save(f"match_{i}", util.match_intervals(source, iv, strict=False))
grid = np.arange(0, 301, 2.0)
beats = np.stack([grid[:-1], grid[1:]], axis=1)
save("match_beats", beats)
save("match_beats_shifted", beats + 1)
save("match_beats_out", util.match_intervals(beats + 1, beats, strict=False))
ev_a = rng.integers(0, 50, size=90).astype(float)
ev_b = np.concatenate([[0], rng.integers(0, 50, size=50) + 0.5 * rng.integers(0, 2, size=50), [60]])
save("events_from", ev_a)
save("events_to", ev_b)
for left in (False, True):
    for right in (False, True):
        if left or right:
            save(f"events_{left}_{right}", util.match_events(ev_a, ev_b, left=left, right=right))
save("events_exact", util.match_events(ev_a[:20], ev_a, left=False, right=False))

# interp_broadcast.blood
f1, f2 = np.cumsum(rng.random(5)), np.cumsum(rng.random(5))[::-1].copy()
at = np.concatenate([np.linspace(-0.1, f1[-1] + 0.2, 23), f1, (f1[1:] + f1[:-1]) / 2])
save("interp_f1", f1)
save("interp_f2", f2)
save("interp_at", at)
for kind in ("linear", "nearest", "nearest-up", "zero", "previous", "next"):
    save(f"interp_{kind}", util.interp_broadcast(x1=x3, x1_pos=f1, x2=x3[1:], x2_pos=f2, interp_pos=at, kind=kind,
                                                 fill_value=0.5))
save("interp_default", util.interp_broadcast(x1=x3, x1_pos=f1, x2=x3 ** 2, x2_pos=f2))
save("interp_add", util.interp_broadcast(x1=x3, x1_pos=f1, x2=x3 ** 2, x2_pos=f2, op=np.add))
for kind in ("quadratic", "cubic"):
    save(f"interp_{kind}", util.interp_broadcast(x1=x3, x1_pos=f1, x2=x3[1:], x2_pos=f2, interp_pos=at, kind=kind,
                                                 fill_value=0.5))

# Odd shapes and less common options
odd = np.round(rng.normal(size=(3, 1, 7, 2)), 1)
odd[1, 0, ::2] = 0
save("odd", odd)
for i, (norm, axis, fill) in enumerate([(0.5, 2, True), (1.7, -3, None), (np.inf, -2, True), (-np.inf, 1, False)]):
    save(f"odd_norm_{i}", util.normalize(odd, norm=norm, axis=axis, fill=fill, threshold=0.3))
save("odd_frame", util.frame(odd, frame_length=3, hop_length=4, axis=2))
save("odd_frame_neg", util.frame(odd, frame_length=3, hop_length=2, axis=-2))
save("odd_sync", util.sync(odd, [6, 2, 2], axis=2, aggregate=np.std))
save("odd_sync_empty", util.sync(odd, [], axis=2))
save("odd_unique", util.count_unique(odd, axis=2))
save("odd_cyclic", util.cyclic_gradient(odd, axis=1))
save("frame_z", util.frame(z3, frame_length=4, hop_length=2))
save("phasor_z", util.phasor(x3, mag=z3[:1, :, :1]))
hole = p[0].copy()
hole[[20, 71]] = np.nan
save("peaks_nan_x", hole)
for method in ("greedy", "dp_count", "dp_value"):
    save(f"peaks_nan_{method}", util.peak_pick(hole, pre_max=2, post_max=3, pre_avg=4, post_avg=5, delta=0.1, wait=1,
                                               method=method))
# Disjoint targets with gaps, out of order, for queries inside, across and beyond them
gaps = np.stack([grid[:40], grid[:40] + rng.choice([0, 1, 2], size=40)], axis=1)[rng.permutation(40)]
probe = np.sort(np.round(rng.uniform(-5, 95, size=(70, 2)) * 2) / 2, axis=1)
probe[::2, 1] = probe[::2, 0]
save("match_gaps", gaps)
save("match_probe", probe)
save("match_gaps_out", util.match_intervals(probe, gaps, strict=False))
