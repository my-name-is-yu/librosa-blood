"""Times this library against Python librosa on the same 30 seconds of audio.

    python bench/compare.py [NAME_PART] [--float32] [--json FILE]

Needs librosa and `blood` on the PATH. Both sides use one thread and report the fastest of several runs.
Python gets float64 input, which is what the Blood library computes with, unless --float32 is given.
"""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import json
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import librosa

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SR = 22050


def signal():
    """Plucked notes, clicks and noise: 30 seconds at 22050 Hz."""
    rng = np.random.default_rng(0)
    t = np.arange(30 * SR) / SR
    y = 0.002 * rng.normal(size=t.size)
    for i, midi in enumerate(np.tile([60, 64, 67, 72, 71, 67, 65, 69], 8)[:60]):
        k = int(i * 0.5 * SR)
        s = t[: t.size - k][: SR]
        f = 440 * 2 ** ((midi - 69) / 12)
        note = sum(np.sin(2 * np.pi * f * h * s) / h for h in range(1, 9)) * np.exp(-4 * s)
        y[k : k + s.size] += 0.2 * note
        y[k : k + 200] += 0.3 * rng.normal(size=200) * np.exp(-np.arange(200) / 30)
    return 0.9 * y / np.abs(y).max()


def cases(y):
    """The same work as bench/main.blood, by name."""
    L = librosa
    F = L.feature
    d = L.stft(y)
    s, p = np.abs(d), np.abs(d) ** 2
    db = L.power_to_db(p)
    freqs = L.fft_frequencies()
    h = [1, 2, 3, 4]
    mel, mfcc = F.melspectrogram(y=y), F.mfcc(y=y)
    c = L.cqt(y)
    mag = np.abs(c)
    env = L.onset.onset_strength(y=y)
    tg = F.tempogram(onset_envelope=env)
    r = L.segment.recurrence_matrix(mfcc, mode="affinity")
    prob = L.util.softmask(F.chroma_stft(y=y), np.full((12, d.shape[1]), 0.5, dtype=y.dtype)) + 0.01
    state = prob / prob.sum(axis=0)
    stay = L.sequence.transition_loop(12, 0.9)
    frames = list(range(0, 1200, 10))
    re = lambda sr, kind="soxr_hq": lambda: L.resample(y, orig_sr=SR, target_sr=sr, res_type=kind)
    return {
        "stft": lambda: L.stft(y),
        "stft_400": lambda: L.stft(y, n_fft=400, hop_length=160),
        "istft": lambda: L.istft(d),
        "abs": lambda: np.abs(d),
        "magphase": lambda: L.magphase(d),
        "reassigned_spectrogram": lambda: L.reassigned_spectrogram(y),
        "phase_vocoder": lambda: L.phase_vocoder(d, rate=1.3),
        "griffinlim_4": lambda: L.griffinlim(s, n_iter=4),
        "iirt": lambda: L.iirt(y),
        "power_to_db": lambda: L.power_to_db(p),
        "amplitude_to_db": lambda: L.amplitude_to_db(s),
        "db_to_power": lambda: L.db_to_power(db),
        "db_to_amplitude": lambda: L.db_to_amplitude(db),
        "perceptual_weighting": lambda: L.perceptual_weighting(p, freqs),
        "pcen": lambda: L.pcen(s),
        "fmt": lambda: L.fmt(y),
        "melspectrogram": lambda: F.melspectrogram(y=y),
        "mfcc": lambda: F.mfcc(y=y),
        "chroma_stft": lambda: F.chroma_stft(y=y),
        "spectral_centroid": lambda: F.spectral_centroid(y=y),
        "spectral_bandwidth": lambda: F.spectral_bandwidth(y=y),
        "spectral_contrast": lambda: F.spectral_contrast(y=y),
        "spectral_rolloff": lambda: F.spectral_rolloff(y=y),
        "spectral_flatness": lambda: F.spectral_flatness(y=y),
        "poly_features": lambda: F.poly_features(y=y),
        "rms": lambda: F.rms(y=y),
        "zero_crossing_rate": lambda: F.zero_crossing_rate(y),
        "logfrequency_spectrogram": lambda: F.logfrequency_spectrogram(y=y),
        "pitch_spectrogram": lambda: F.pitch_spectrogram(y=y),
        "hpss": lambda: L.decompose.hpss(s),
        "interp_harmonics": lambda: L.interp_harmonics(s, freqs=freqs, harmonics=h),
        "salience": lambda: L.salience(s, freqs=freqs, harmonics=h),
        "mel_to_stft": lambda: F.inverse.mel_to_stft(mel),
        "mfcc_to_mel": lambda: F.inverse.mfcc_to_mel(mfcc),
        "delta": lambda: F.delta(mfcc),
        "stack_memory": lambda: F.stack_memory(mfcc, n_steps=3),
        "decompose_8": lambda: L.decompose.decompose(s, n_components=8),
        "pitch_nmf": lambda: L.decompose.pitch_nmf(s),
        "mel_filter": lambda: L.filters.mel(sr=SR, n_fft=2048),
        "chroma_filter": lambda: L.filters.chroma(sr=SR, n_fft=2048),
        "semitone_filterbank": lambda: L.filters.semitone_filterbank(),
        "cqt": lambda: L.cqt(y),
        "vqt": lambda: L.vqt(y),
        "hybrid_cqt": lambda: L.hybrid_cqt(y),
        "pseudo_cqt": lambda: L.pseudo_cqt(y),
        "icqt": lambda: L.icqt(c),
        "griffinlim_cqt_2": lambda: L.griffinlim_cqt(mag, n_iter=2),
        "chroma_cqt": lambda: F.chroma_cqt(y=y),
        "chroma_cens": lambda: F.chroma_cens(y=y),
        "tonnetz": lambda: F.tonnetz(y=y),
        "resample_halve": re(11025),
        "resample_double": re(44100),
        "resample_16000": re(16000),
        "resample_fractional": re(20811.3),
        "resample_vhq": re(16000, "soxr_vhq"),
        "resample_qq": re(16000, "soxr_qq"),
        "resample_polyphase": re(16000, "polyphase"),
        "resample_fft": re(16000, "fft"),
        "autocorrelate": lambda: L.autocorrelate(y),
        "lpc_16": lambda: L.lpc(y, order=16),
        "zero_crossings": lambda: L.zero_crossings(y),
        "envelope": lambda: L.envelope(y),
        "mu_compress": lambda: L.mu_compress(y),
        "mu_expand": lambda: L.mu_expand(y, quantize=False),
        "tone": lambda: L.tone(440.0, duration=30),
        "chirp": lambda: L.chirp(fmin=100, fmax=5000, duration=30),
        "preemphasis": lambda: L.effects.preemphasis(y),
        "deemphasis": lambda: L.effects.deemphasis(y),
        "trim": lambda: L.effects.trim(y),
        "split": lambda: L.effects.split(y),
        "harmonic": lambda: L.effects.harmonic(y),
        "time_stretch": lambda: L.effects.time_stretch(y, rate=1.3),
        "pitch_shift": lambda: L.effects.pitch_shift(y, sr=SR, n_steps=3),
        "tremolo": lambda: L.effects.tremolo(y, sr=SR, rate=5, depth=0.5),
        "vibrato": lambda: L.effects.vibrato(y, sr=SR, rate=5, depth=0.5),
        "yin": lambda: L.yin(y, fmin=65, fmax=2093),
        "pyin": lambda: L.pyin(y, fmin=65, fmax=2093),
        "piptrack": lambda: L.piptrack(y=y),
        "estimate_tuning": lambda: L.estimate_tuning(y=y),
        "onset_strength": lambda: L.onset.onset_strength(y=y),
        "onset_detect": lambda: L.onset.onset_detect(onset_envelope=env),
        "beat_track": lambda: L.beat.beat_track(onset_envelope=env),
        "plp": lambda: L.beat.plp(onset_envelope=env),
        "tempo": lambda: F.tempo(onset_envelope=env),
        "tempogram": lambda: F.tempogram(onset_envelope=env),
        "fourier_tempogram": lambda: F.fourier_tempogram(onset_envelope=env),
        "tempogram_ratio": lambda: F.tempogram_ratio(tg=tg),
        "recurrence_matrix": lambda: L.segment.recurrence_matrix(mfcc),
        "recurrence_cosine_affinity": lambda: L.segment.recurrence_matrix(mfcc, metric="cosine", mode="affinity"),
        "cross_similarity": lambda: L.segment.cross_similarity(mfcc, mfcc),
        "recurrence_to_lag": lambda: L.segment.recurrence_to_lag(r),
        "path_enhance_15": lambda: L.segment.path_enhance(r, 15),
        "agglomerative_20": lambda: L.segment.agglomerative(mfcc, 20),
        "nn_filter": lambda: L.decompose.nn_filter(mfcc),
        "dtw": lambda: L.sequence.dtw(mfcc, mfcc),
        "rqa": lambda: L.sequence.rqa(r),
        "viterbi_discriminative": lambda: L.sequence.viterbi_discriminative(state, stay),
        "normalize": lambda: L.util.normalize(mfcc),
        "softmask": lambda: L.util.softmask(r, r),
        "sync_mean": lambda: L.util.sync(mfcc, frames),
        "sync_median": lambda: L.util.sync(mfcc, frames, aggregate=np.median),
    }


def fastest(work, budget=0.4):
    work()  # compiles numba code
    best, total, runs = np.inf, 0.0, 0
    while runs < 3 or (total < budget and runs < 200):
        start = time.perf_counter()
        work()
        took = time.perf_counter() - start
        best, total, runs = min(best, took), total + took, runs + 1
    return 1000 * best


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("only", nargs="?", default="")
    args.add_argument("--float32", action="store_true")
    args.add_argument("--json")
    args.add_argument("--skip-python", action="store_true", help="time the Blood side only")
    args = args.parse_args()
    y = signal()
    with tempfile.TemporaryDirectory() as tmp:
        exe, wav = os.path.join(tmp, "bench"), os.path.join(tmp, "y.npy")
        np.save(wav, y)
        subprocess.run(["blood", "build", "bench.main", "-o", exe], cwd=ROOT, check=True, stdout=sys.stderr)
        out = subprocess.run([exe, wav, args.only], check=True, stdout=subprocess.PIPE, text=True).stdout
    blood = {name: float(ms) for name, ms in (line.split("\t") for line in out.splitlines())}
    python = {}
    if not args.skip_python:
        work = cases(y.astype(np.float32) if args.float32 else y)
        python = {name: fastest(work[name]) for name in blood}
    print(f"{'function':28}{'blood ms':>10}{'python ms':>11}{'speedup':>9}")
    for name in sorted(blood, key=lambda n: python.get(n, 0) / blood[n]):
        ref = python.get(name)
        print(f"{name:28}{blood[name]:10.3f}" + (f"{ref:11.3f}{ref / blood[name]:8.2f}x" if ref else ""))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"blood": blood, "python": python}, f, indent=1)


if __name__ == "__main__":
    main()
