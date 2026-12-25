"""Fixtures for core/audio*, core/resample and core/streaming.

Needs the `samplerate` package besides librosa. If it is not in the environment, install it to a
directory and add that to PYTHONPATH.
"""
import os
import numpy as np
import librosa
import samplerate
import soundfile as sf
from fixture import ROOT, save

rng = np.random.default_rng(7)
DIR = os.path.join(ROOT, "audio")
os.makedirs(DIR, exist_ok=True)


def put(name, value):
    save(f"audio/{name}", np.asarray(value, dtype=float))


def put32(name, value):
    """For values that float32 holds exactly, or that are only compared loosely."""
    save(f"audio/{name}", np.asarray(value, dtype="f4"))


def path(name):
    return os.path.join(DIR, name)


def bandlimited(n, sr, top, parts=12):
    """A sum of sines below `top` Hz, faded in and out so that the edges hold little energy."""
    t = np.arange(n) / sr
    f = rng.uniform(20, top, parts)
    p = rng.uniform(0, 2 * np.pi, parts)
    return (np.sin(2 * np.pi * f[:, None] * t + p[:, None]).sum(axis=0) / parts) * np.hanning(n)


# Resampling
noise = rng.normal(size=(2, 151))
put("noise", noise)
for name, a, b in [("up", 3, 4), ("down", 44100, 22050), ("odd", 1000, 700), ("wide", 100, 350)]:
    put(f"fft_{name}", librosa.resample(noise, orig_sr=a, target_sr=b, res_type="fft"))
    put(f"fft_even_{name}", librosa.resample(noise[:, :150], orig_sr=a, target_sr=b, res_type="scipy"))
    put(f"poly_{name}", librosa.resample(noise, orig_sr=a, target_sr=b, res_type="polyphase"))
    put(f"qq_{name}", librosa.resample(noise, orig_sr=a, target_sr=b, res_type="soxr_qq"))
    # samplerate works in float32, so it gets input that float32 holds exactly.
    put(f"linear_{name}", librosa.resample(noise.astype("f4"), orig_sr=a, target_sr=b, res_type="linear"))
    put(f"hold_{name}", librosa.resample(noise.astype("f4"), orig_sr=a, target_sr=b, res_type="zero_order_hold"))
put("scaled", librosa.resample(noise, orig_sr=3, target_sr=4, res_type="fft", scale=True))
put("unfixed", librosa.resample(noise, orig_sr=8000, target_sr=11025, res_type="soxr_qq", fix=False))

for name, a, b, n in [("halve", 44100, 22050, 1400), ("double", 22050, 44100, 600), ("studio", 22050, 48000, 600),
                      ("real", 1000.5, 1234.7, 700), ("detune", 22050, 22050 / 1.0594630943592953, 700)]:
    x = bandlimited(n, a, 0.55 * min(a, b) / 2)
    x = x.astype("f4").astype(float)
    put32(f"soxr_in_{name}", x)
    # soxr itself strays by up to 1e-3 from its vhq result in the low modes at rates without a small ratio.
    for q in ("vhq", "hq", "mq", "lq") if name in ("halve", "studio") else ("vhq", "hq"):
        put32(f"soxr_{q}_{name}", librosa.resample(x, orig_sr=a, target_sr=b, res_type=f"soxr_{q}"))
x = bandlimited(1200, 44100, 0.9 * 11025)
x = x.astype("f4").astype(float)
put32("soxr_in_edge", x)
put32("soxr_hq_edge", librosa.resample(x, orig_sr=44100, target_sr=22050))

# Files
sr = 44100
left = 0.5 * bandlimited(2000, sr, 9000)
right = 0.5 * bandlimited(2000, sr, 9000)
stereo = np.stack([left, right])
for name, subtype, fmt in [("u8", "PCM_U8", "WAV"), ("s16", "PCM_16", "WAV"), ("s24", "PCM_24", "WAV"), ("s32", "PCM_32", "WAV"),
                           ("f32", "FLOAT", "WAV"), ("f64", "DOUBLE", "WAV"), ("x24", "PCM_24", "WAVEX"), ("xf32", "FLOAT", "WAVEX")]:
    # The samples run past full scale, to test clipping.
    y = stereo[:, 900:961] * 5
    sf.write(path(f"{name}.wav"), y.T, 8000, subtype=subtype, format=fmt)
    put(f"wav_{name}", librosa.load(path(f"{name}.wav"), sr=None, mono=False, dtype=np.float64)[0])
put("wav_in", stereo[:, 900:961] * 5)
sf.write(path("six.wav"), (rng.normal(size=(40, 6)) * 0.2), 48000, subtype="PCM_16")
put("wav_six", librosa.load(path("six.wav"), sr=None, mono=False, dtype=np.float64)[0])
sf.write(path("mono.wav"), left[1000:1500], 22050, subtype="PCM_16")
put("wav_mono", librosa.load(path("mono.wav"), dtype=np.float64)[0])
sf.write(path("stereo.wav"), stereo.T, sr, subtype="PCM_16")
for name, subtype in [("f16", "PCM_16"), ("f24", "PCM_24"), ("f8", "PCM_S8")]:
    sf.write(path(f"{name}.flac"), stereo[:, 700:1000].T, sr, subtype=subtype)
    put(f"flac_{name}", librosa.load(path(f"{name}.flac"), sr=None, mono=False, dtype=np.float64)[0])


def load(**kwargs):
    return librosa.load(path("stereo.wav"), dtype=np.float64, **kwargs)[0]


put32("load_default", load())
put32("load_stereo", load(mono=False))
put32("load_native", load(sr=None))
put32("load_part", load(sr=None, offset=0.01, duration=0.0123))
put32("load_tail", load(sr=None, offset=-0.005))
put("durations", [librosa.get_duration(path=path("stereo.wav")), librosa.get_duration(y=stereo, sr=sr),
                  librosa.get_duration(S=np.zeros((5, 17)), sr=8000), librosa.get_duration(S=np.zeros((5, 17)), n_fft=511, hop_length=100, center=False)])


# Streaming
def blocks(name, **kwargs):
    got = list(librosa.stream(path("stereo.wav"), dtype=np.float64, **kwargs))
    put(f"stream_{name}_lens", [b.shape[-1] for b in got])
    put32(f"stream_{name}", np.concatenate(got, axis=-1))


blocks("plain", block_length=3, frame_length=512, hop_length=128, sr=None)
blocks("stereo", block_length=2, frame_length=200, hop_length=50, sr=None, mono=False, offset=0.01, duration=0.02, fill_value=0.25)
blocks("sparse", block_length=1, frame_length=50, hop_length=400, sr=None)
blocks("tail", block_length=2, frame_length=128, hop_length=64, sr=None, offset=-0.01, warm_up=True)
blocks("half", block_length=2, frame_length=256, hop_length=64)
blocks("half_stereo", block_length=2, frame_length=300, hop_length=100, mono=False, warm_up=True, fill_value=0, res_type="soxr_qq")

# Mixing
a, b, c = rng.normal(size=20), rng.normal(size=(2, 25)), rng.normal(size=(2, 3, 18))
put("mix_a", a), put("mix_b", b), put("mix_c", c)
put("mono_one", librosa.to_mono(c))
put("mono_pad", librosa.to_mono(a, b, c))
put("mono_trim_sum", librosa.to_mono(a, b, c, pad=False, norm=False))
put("stereo_both", librosa.to_stereo(left=a, right=c))
put("stereo_trim_sum", librosa.to_stereo(left=a, right=b, pad=False, norm=False))
put("stereo_right", librosa.to_stereo(left=None, right=b))
put("stereo_keep", librosa.to_stereo(left=a, right=b, downmix=False))
put("stereo_keep_left", librosa.to_stereo(left=b, right=None, downmix=False))
put("multi", librosa.to_multi(a, b, c))
put("multi_trim_sum", librosa.to_multi(a, b, c, pad=False, norm=False))
put("multi_keep", librosa.to_multi(b, b[:, :10], downmix=False))

# Analysis
y = rng.normal(size=(2, 60))
put("y", y)
put("autocorr", librosa.autocorrelate(y))
put("autocorr_7", librosa.autocorrelate(y, max_size=7))
z = y + 1j * rng.normal(size=y.shape)
save("audio/z", z)
save("audio/autocorr_z", librosa.autocorrelate(z, max_size=20))
put("lpc_1", librosa.lpc(y, order=1))
put("lpc_16", librosa.lpc(y, order=16))
put("lpc_30", librosa.lpc(y[0], order=30))
q = np.round(y * 2) / 4
q[0, 5] = -0.0
put("q", q)
put("zc", librosa.zero_crossings(q))
put("zc_sign", librosa.zero_crossings(q, zero_pos=False, pad=False))
put("zc_exact", librosa.zero_crossings(q, threshold=0))
put("zc_max", librosa.zero_crossings(q, threshold=0.3, ref_magnitude=np.max))
put("zc_mean", librosa.zero_crossings(q, threshold=1, ref_magnitude=np.mean))
put("zc_median", librosa.zero_crossings(q, threshold=1, ref_magnitude=np.median))
put("zc_value", librosa.zero_crossings(q, threshold=0.1, ref_magnitude=3))
KINDS = ("max", "min", "max_abs", "median", "percentile")
MODES = ("reflect", "constant", "nearest", "mirror", "wrap")
put("env", [[[librosa.envelope(y, frame_length=n, hop_length=5, kind=k, mode=m, center=c, percentile=30)
              for c in (True, False)] for m in MODES] for k in KINDS for n in (8, 15, 200)])
put("env_default", librosa.envelope(np.tile(y, 30)))
put("env_p100", librosa.envelope(y, kind="percentile", frame_length=9, hop_length=1))

# Synthesis
put("clicks_times", librosa.clicks(times=[0.01, 0.05, 0.0801], sr=8000, click_duration=0.04))
put("clicks_frames", librosa.clicks(frames=[1, 3, 4, 90], hop_length=100, sr=8000, length=500, click_freq=600))
put("clicks_custom", librosa.clicks(times=[0.001, 0.004], sr=8000, click=b))
put("tone", librosa.tone(440, sr=8000, length=200))
put("tone_phi", librosa.tone(440.5, sr=8000, duration=0.02, phi=1, taper=True))
put("tone_short", librosa.tone(30, sr=8000, length=21, taper=True))
put("chirp", librosa.chirp(fmin=100, fmax=1500, sr=8000, length=300))
put("chirp_linear", librosa.chirp(fmin=1500, fmax=100, sr=8000, duration=0.04, linear=True, phi=0.3))
put("chirp_flat", librosa.chirp(fmin=300, fmax=300, sr=8000, duration=0.02))
put("chirp_over", librosa.chirp(fmin=20, fmax=6000, sr=8000, duration=0.04))
put("chirp_weights", [librosa.chirp(fmin=20, fmax=6000, sr=8000, duration=0.02, linear=lin, weighting=w)
                      for lin in (False, True) for w in "ABCDZ"])
put("shepard", librosa.shepard_tone(440, sr=8000, length=200))
put("shepard_flat", librosa.shepard_tone(55, sr=8000, duration=0.03, weighting=None, taper=True))
put("scale", librosa.shepard_scale(440, sr=8000, length=1001))
put("scale_down", librosa.shepard_scale(3000, sr=8000, duration=0.1, n_steps=-7, bins_per_octave=5, tuning=0.2, weighting="C"))
put("scale_pyth", librosa.shepard_scale(220, sr=8000, length=700, n_steps=9, bins_per_octave=7, intervals="pythagorean"))
put("scale_ratios", librosa.shepard_scale(220, sr=8000, length=700, n_steps=5, intervals=[1, 1.5, 1.25]))
for ji in ("ji3", "ji5", "ji7"):
    put("scale_" + ji, librosa.shepard_scale(220, sr=8000, length=400, n_steps=15, intervals=ji))
put("risset", librosa.shepard_risset_glissando(440, sr=8000, duration=0.05))
put("risset_down", librosa.shepard_risset_glissando(440, sr=8000, length=300, n_octaves=-0.5, weighting=None))

# Mu-law
x = np.concatenate([np.linspace(-1, 1, 101), rng.uniform(-1, 1, 100), rng.normal(size=20) * 1e-4])
put("mu_x", x)
put("mu", librosa.mu_compress(x))
put("mu_real", librosa.mu_compress(x, quantize=False))
put("mu_15", librosa.mu_compress(x, mu=15))
put("mu_10", librosa.mu_compress(x, mu=10.5))
put("mu_back", librosa.mu_expand(librosa.mu_compress(x)))
put("mu_back_real", librosa.mu_expand(x, mu=100, quantize=False))

# Long windows over few samples with ties
few = np.round(rng.normal(size=(2, 1, 13)), 1)
put("env_few_y", few)
for size in (2, 9, 100):
    for p in (0, 50, 99.9):
        put(f"env_few_{size}_{int(p)}", librosa.envelope(few, frame_length=size, hop_length=1, kind="percentile", percentile=p, mode="mirror"))
