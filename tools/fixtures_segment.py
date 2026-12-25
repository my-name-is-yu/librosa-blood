"""Fixtures for librosa.segment: run with the Python librosa environment."""
import warnings
import numpy as np
from librosa import segment as sg
from fixture import save as _save

warnings.simplefilter("ignore")
rng = np.random.default_rng(3)


def save(name, value):
    _save("segment/" + name, np.asarray(value, dtype=np.float64))


def save32(name, value):
    """For matrices of zeros and ones."""
    _save("segment/" + name, np.asarray(value, dtype="f4"))


# Similarity
X = np.cumsum(rng.normal(size=(4, 26)), axis=1)
Y = np.cumsum(rng.normal(size=(4, 17)), axis=1)
save("x", X)
save("y", Y)
MODES = ["connectivity", "distance", "affinity"]
for mode in MODES:
    save("rec_" + mode, sg.recurrence_matrix(X, mode=mode))
    save("cross_" + mode, sg.cross_similarity(X, Y, mode=mode))
    save("rec_mutual_" + mode, sg.recurrence_matrix(X, mode=mode, mutual=True, k=(4, 9), width=3, self=True))
    save("cross_mutual_" + mode, sg.cross_similarity(X, Y, mode=mode, mutual=True, k=(3, None)))
for m in ["sqeuclidean", "cityblock", "chebyshev", "cosine", "correlation", "canberra", "braycurtis", "mahalanobis"]:
    # Many neighbours, so that scikit-learn searches exhaustively.
    save("rec_" + m, sg.recurrence_matrix(X, metric=m, k=12, mode="distance"))
save("rec_haversine", sg.recurrence_matrix(X[:2] / 9, metric="haversine", k=5, mode="distance"))
Z = np.where(rng.random(X.shape) < 0.15, np.nan, X)
save("x_nan", Z)
save("rec_nan_euclidean", sg.recurrence_matrix(Z, metric="nan_euclidean", k=5, mode="distance"))
C = X.copy()
C[:, [3, 9]] = 1  # A constant vector has no correlation with anything.
save("rec_constant", sg.recurrence_matrix(C, metric="correlation", k=3, mode="distance"))
P = np.round(np.abs(X[0][:, None] - X[0][None, :]), 9)
save("rec_precomputed", sg.recurrence_matrix(P, metric="precomputed", k=5, mode="distance"))

BANDWIDTHS = ["med_k_scalar", "mean_k", "gmean_k", "mean_k_avg", "gmean_k_avg", "mean_k_avg_and_pair"]
for b in BANDWIDTHS:
    save("rec_bw_" + b, sg.recurrence_matrix(X, mode="affinity", bandwidth=b, k=(5, 3), mutual=True))
    save("cross_bw_" + b, sg.cross_similarity(X, Y, mode="affinity", bandwidth=b, k=4))
    save("cross_full_" + b, sg.cross_similarity(X[:, :9], Y[:, :12], mode="affinity", bandwidth=b, k=2, full=True))
save("rec_full", sg.recurrence_matrix(X, mode="affinity", bandwidth="mean_k", full=True, width=2, k=3, self=True))
save("rec_full_distance", sg.recurrence_matrix(X, mode="distance", full=True, self=True))
B = rng.uniform(0.5, 3, size=(17, 26))
save("bandwidths", B)
save("cross_scalar", sg.cross_similarity(X, Y, mode="affinity", bandwidth=2.5))
save("cross_matrix", sg.cross_similarity(X, Y, mode="affinity", bandwidth=B))
M = rng.normal(size=(2, 3, 15))
save("multi", M)
save("rec_multi", sg.recurrence_matrix(M, k=4, mode="distance"))
save("rec_multi_axis", sg.recurrence_matrix(np.moveaxis(M, -1, 0), k=4, mode="distance", axis=0))
save("cross_multi", sg.cross_similarity(M, M[..., 3:12] + 0.1, k=4, mode="distance"))

# Equally distant neighbours: through trees, exhaustively, and in blocks of 256.
T = rng.integers(0, 3, size=(3, 280)).astype(float)
save32("ties", T)
for m in ["euclidean", "cityblock", "chebyshev", "canberra", "braycurtis", "hamming",
          "jaccard", "dice", "rogerstanimoto", "russellrao", "sokalmichener", "sokalsneath"]:
    if m == "dice":
        # NaN between columns of zeros
        rec = sg.recurrence_matrix(T[:, :90] + 1, metric=m, k=5)
    else:
        rec = sg.recurrence_matrix(T[:, :90], metric=m, k=5)
    # One row per column of the matrix
    save32("ties_tree_" + m, np.nonzero(rec.T)[1].reshape((90, 5)))
for m in ["euclidean", "sqeuclidean", "cityblock"]:
    rec = sg.recurrence_matrix(T, metric=m, k=139)
    save32("ties_block_" + m, rec.sum(axis=1))
    rec = sg.cross_similarity(T[:, :90], T[:, 90:120], metric=m, k=16)
    save32("ties_cross_" + m, np.nonzero(rec.T)[1].reshape((90, 16)))
D = np.repeat(rng.normal(size=(20, 3)), 14, axis=1)
save("duplicates", D)
save32("rec_duplicates", sg.recurrence_matrix(D, k=6, metric="cityblock"))

# Lag
R = rng.random((7, 7))
save("r", R)
for pad in (True, False):
    for axis in (0, 1):
        lag = sg.recurrence_to_lag(R, pad=pad, axis=axis)
        save(f"lag_{int(pad)}{axis}", lag)

# Clustering
A = np.cumsum(rng.normal(size=(5, 60)), axis=1)
save("a", A)
save("agglomerative", [np.isin(np.arange(60), sg.agglomerative(A, k)) for k in range(1, 61)])
I = rng.integers(0, 2, size=(2, 130)).astype(float)
save32("i", I)
save32("agglomerative_ties", [np.isin(np.arange(130), sg.agglomerative(I, k)) for k in range(1, 131, 4)])
save("subsegment", sg.subsegment(A, np.array([7, 20, 23, 41]), n_segments=4))
save("subsegment_one", sg.subsegment(A.T, np.array([7, 41]), n_segments=1, axis=0))
save("agglomerative_multi", sg.agglomerative(M, 6))

# Path enhancement
E = rng.normal(size=(2, 14, 11))
save("e", E)
save("path", sg.path_enhance(E[0], 5))
save("path_options", sg.path_enhance(E[0], 6, window="hamming", max_ratio=1.5, min_ratio=0.8, n_filters=4, zero_mean=True, clip=False))
save("path_one", sg.path_enhance(E[0], 5, window="ones", max_ratio=0.5, n_filters=1))
save("path_multi", sg.path_enhance(E, 4, n_filters=2, mode="constant", cval=0.5, origin=(0, 1, -2)))
save("path_tiny", np.stack([sg.path_enhance(E[0], 2, window=w) for w in ("hann", "ones")]))

# Diagonal convolution
u, v, K = rng.normal(size=4), rng.normal(size=3), rng.normal(size=(4, 3))
save("u", u)
save("v", v)
save("k", K)
for mode in ("full", "same", "valid"):
    for b in ("fill", "symm", "wrap", "reflect", "edge"):
        save(f"diag_{mode}_{b}", np.concatenate(
            [sg.diagonal_convolve(E, K, k=k, mode=mode, boundary=b, fillvalue=0.7) for k in (-3, 0, 2)], axis=-1))
save("diag_separable", sg.diagonal_convolve(E, (u, v)))
save("diag_line", sg.diagonal_convolve(E, u))
big = E[0] @ E[0].T
save("novelty", sg.recurrence_novelty(big, n=5, clip=False))
save("novelty_default", sg.recurrence_novelty(big))
save("novelty_options", sg.recurrence_novelty(big, n=6, window="gaussian", var=0.7, norm=None, exclude=True, boundary="reflect"))
save("novelty_kernel", sg.recurrence_novelty(E, kernel=K, exclude=True, fillvalue=0.3))
