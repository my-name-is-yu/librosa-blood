"""Fixtures for librosa.sequence: run with the Python librosa environment."""
import warnings
import numpy as np
from librosa import sequence as sq
from fixture import save as _save

warnings.simplefilter("ignore")
rng = np.random.default_rng(1)

def save(name, value):
    _save("sequence/" + name, np.asarray(value, dtype=np.float64))

# dtw
X = rng.random((3, 12))
Y = rng.random((3, 17))
save("x", X)
save("y", Y)

def dtw(name, *args, **kw):
    D, wp, steps = sq.dtw(*args, return_steps=True, **kw)
    save(name + "_d", D)
    save(name + "_p", wp)
    save(name + "_s", steps)

METRICS = ["euclidean", "sqeuclidean", "cityblock", "chebyshev", "cosine", "correlation", "canberra", "braycurtis", "hamming"]
for m in METRICS:
    save("dtw_" + m, sq.dtw(X - 0.5, Y - 0.5, metric=m, backtrack=False))
save("dtw_seuclidean", sq.dtw(X, Y, metric="seuclidean", backtrack=False))
save("dtw_jensenshannon", sq.dtw(X, Y, metric="jensenshannon", backtrack=False))
dtw("dtw", X, Y)
dtw("dtw_sub", X, Y, subseq=True)
dtw("dtw_sub_flip", Y, X, subseq=True)
dtw("dtw_band", X, Y, global_constraints=True, band_rad=0.3)
dtw("dtw_band_tall", Y, X, global_constraints=True, band_rad=0.3)
SIGMA = np.array([[1, 1], [1, 2], [2, 1]])
dtw("dtw_sigma", X, Y, step_sizes_sigma=SIGMA, weights_add=np.array([0.0, 0.1, 0.2]), weights_mul=np.array([1.0, 1.5, 2.0]))
dtw("dtw_sigma_sub", X, Y, step_sizes_sigma=SIGMA, subseq=True)
dtw("dtw_weights", X, Y, weights_add=np.array([0.3, 0.0, 0.1]), weights_mul=np.array([2.0, 1.0, 1.0]))
C = rng.integers(0, 4, size=(9, 6)).astype(float)
save("c", C)
dtw("dtw_cost", C=C)
dtw("dtw_cost_sub", C=C, subseq=True)
X3 = rng.random((2, 3, 8))
Y3 = rng.random((2, 3, 10))
save("x3", X3)
save("y3", Y3)
dtw("dtw_multi", X3, Y3)
_, _, steps = sq.dtw(X, Y, subseq=True, return_steps=True)
save("backtrack_start", sq.dtw_backtracking(steps, subseq=True, start=7))
_, wp = sq.dtw(X, Y)
save("path_steps", sq.path_to_steps(wp))
save("path_steps_inv", sq.path_to_steps(wp, inverse=True))
_, wp = sq.dtw(X, Y, step_sizes_sigma=SIGMA)
save("path_steps_gap", sq.path_to_steps(wp))
save("path_steps_gap_inv", sq.path_to_steps(wp, inverse=True))

# rqa
sim = np.where(rng.random((20, 24)) < 0.45, rng.random((20, 24)), 0.0)
for k in range(16):
    if k % 5:
        sim[k + 2, k + 5] = 1.0
save("sim", sim)
for name, kw in {
    "rqa": {},
    "rqa_small_gaps": dict(gap_onset=0.3, gap_extend=0.1),
    "rqa_plain": dict(gap_onset=0.3, gap_extend=0.1, knight_moves=False),
    "rqa_inf": dict(gap_onset=np.inf, gap_extend=np.inf),
    "rqa_inf_extend": dict(gap_extend=np.inf),
}.items():
    score, path = sq.rqa(sim, **kw)
    save(name + "_score", score)
    save(name + "_path", path.astype(float))

# viterbi
def distribution(shape, axis=-1):
    p = rng.random(shape)
    return p / p.sum(axis=axis, keepdims=True)

trans = distribution((4, 4))
p_init = distribution(4)
p_state = distribution(4)
prob = rng.random((2, 3, 4, 25))
post = distribution((2, 3, 4, 25), axis=-2)
binary = np.stack([distribution((2, 2)) for _ in range(4)])
p_on = rng.random(4)
p_on0 = rng.random(4)
for name in ("trans", "p_init", "p_state", "prob", "post", "binary", "p_on", "p_on0"):
    save("vit_" + name, globals()[name])

def vit(name, f, *args, **kw):
    states, logp = f(*args, return_logp=True, **kw)
    save(name + "_states", states)
    save(name + "_logp", logp)

vit("viterbi", sq.viterbi, prob, trans)
vit("viterbi_init", sq.viterbi, prob, trans, p_init=p_init, transition_min_prob=0.2)
vit("viterbi_disc", sq.viterbi_discriminative, post, trans)
vit("viterbi_disc_opts", sq.viterbi_discriminative, post, trans, p_state=p_state, p_init=p_init, transition_min_prob=0.2)
vit("viterbi_bin", sq.viterbi_binary, prob, binary[0])
vit("viterbi_bin_opts", sq.viterbi_binary, prob, binary, p_state=p_on, p_init=p_on0)
vit("viterbi_bin_1d", sq.viterbi_binary, prob[0, 0, 0], binary[1])

# transitions
save("uniform", sq.transition_uniform(5))
save("loop", sq.transition_loop(4, 0.7))
save("loop_each", sq.transition_loop(3, [0.8, 0.5, 0.25]))
save("cycle", sq.transition_cycle(4, 0.7))
save("cycle_each", sq.transition_cycle(3, [0.8, 0.5, 0.25]))
for n in (8, 9):
    for wrap in (False, True):
        for w in (1, 3, 4, 7):
            save(f"local_{n}_{w}_{int(wrap)}", sq.transition_local(n, w, wrap=wrap))
save("local_hann", sq.transition_local(6, [5, 4, 3, 5, 5, 4], window="hamming", wrap=True))

# Many small random problems with every option, packed into one file per function: a count, then
# numbers and arrays (their rank, shape and elements) in the order the tests read them.
class Tape:
    def __init__(self):
        self.data = []

    def num(self, *xs):
        self.data += [float(x) for x in xs]

    def arr(self, x):
        x = np.asarray(x, float)
        self.data += [x.ndim, *x.shape, *x.ravel()]


rng = np.random.default_rng(77)
tape = Tape()
CASES = 60
STEPS = [None, [(1, 1), (1, 2), (2, 1)], [(1, 1), (3, 1)], [(0, 2), (2, 0), (1, 1)], [(1, 1)]]
tape.num(CASES)
for k in range(CASES):
    n, m = rng.integers(1, 7, 2)
    c = rng.integers(0, 5, (n, m)).astype(float)
    s = STEPS[k % len(STEPS)]
    count = 3 if s is None else len(s)
    add = rng.choice([0, 0.5, 1, -0.2], count)
    mul = rng.choice([1, 0.5, 2, 0], count)
    subseq, band, rad = k % 2, k % 3 == 0, rng.choice([0.1, 0.25, 0.5, 1.0])
    tape.arr(c)
    tape.arr(np.zeros((0, 2)) if s is None else s)
    tape.arr(add)
    tape.arr(mul)
    tape.num(subseq, band, rad)
    try:
        r = sq.dtw(C=c.copy(), step_sizes_sigma=None if s is None else np.array(s), weights_add=add, weights_mul=mul,
                   subseq=bool(subseq), global_constraints=band, band_rad=rad, return_steps=True)
    except Exception:
        tape.num(0)
        continue
    tape.num(1)
    for x in r:
        tape.arr(x)
save("tape_dtw", tape.data)

tape = Tape()
tape.num(CASES)
for k in range(CASES):
    while True:
        n, m = rng.integers(1, 8, 2)
        x = rng.choice([0, 0, 0, 1, 2, 0.5, -1, -0.3], (n, m))
        kw = dict(gap_onset=rng.choice([0, 0.3, 1, np.inf]), gap_extend=rng.choice([0, 0.1, 1, np.inf]))
        score, path = sq.rqa(x, knight_moves=k % 3 > 0, **kw)
        path = path.astype(np.int64)
        # Skip the paths that Python follows out of the matrix, from the second column upwards.
        if not len(path) or not (path[0][1] == 1 and path[0][0] >= 2 or path.min() < 0):
            break
    tape.arr(x)
    tape.num(kw["gap_onset"], kw["gap_extend"], k % 3 > 0)
    tape.arr(score)
    tape.arr(path)
save("tape_rqa", tape.data)
