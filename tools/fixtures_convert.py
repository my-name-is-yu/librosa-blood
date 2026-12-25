"""Fixtures for core/convert, core/notation and core/intervals.

Numbers go to .npy files. Text goes to .txt files, one case per line: tab-separated arguments, then the
results joined by "|", or "!" where Python raises.
"""
import itertools
import os

import librosa
import numpy as np
from librosa.core.intervals import INTERVALS

from fixture import ROOT, save

rng = np.random.default_rng(0)


def table(name, rows):
    path = os.path.join(ROOT, "convert", name + ".txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for args, compute in rows:
            try:
                out = compute()
                out = "|".join(str(x) for x in np.atleast_1d(out))
            except (librosa.ParameterError, KeyError):
                out = "!"
            f.write("\t".join([*(str(int(a)) if isinstance(a, bool) else str(a) for a in args), out]) + "\n")


def num(name, value):
    save("convert/" + name, value)


BOOLS = (False, True)

# Time units
ints = np.array([-1025, -513, -512, -511, -1, 0, 1, 2, 7, 511, 512, 513, 1024, 99999])
times = np.concatenate([[-1.5, -0.0001, 0.0, 0.1, 1.0, 512 / 22050, 3.14159], rng.uniform(0, 100, 20)])
num("ints", ints)
num("times", times)
for i, (hop, n_fft, sr) in enumerate([(512, None, 22050), (256, 2048, 44100), (333, 1025, 8000.5)]):
    kw = dict(hop_length=hop, n_fft=n_fft)
    num(f"frames_to_samples_{i}", librosa.frames_to_samples(ints, **kw))
    num(f"samples_to_frames_{i}", librosa.samples_to_frames(ints, **kw))
    num(f"frames_to_time_{i}", librosa.frames_to_time(ints, sr=sr, **kw))
    num(f"time_to_frames_{i}", librosa.time_to_frames(times, sr=sr, **kw))
    num(f"time_to_samples_{i}", librosa.time_to_samples(times, sr=sr))
    num(f"samples_to_time_{i}", librosa.samples_to_time(ints, sr=sr))
    num(f"samples_like_{i}", librosa.samples_like(np.zeros((3, 17)), **kw))
    num(f"times_like_{i}", librosa.times_like(np.zeros((3, 17)), sr=sr, **kw))
num("blocks_to_frames", librosa.blocks_to_frames(ints, block_length=16))
num("blocks_to_samples", librosa.blocks_to_samples(ints, block_length=16, hop_length=333))
num("blocks_to_time", librosa.blocks_to_time(ints, block_length=16, hop_length=333, sr=8000.5))

# Pitch units
freqs = np.concatenate([[0.0, 1e-3, 27.5, 440.0, 999.999, 1000.0, 1000.001, 11025.0], rng.uniform(1, 20000, 40)])
pitch = np.concatenate([[-12.0, 0.0, 59.5, 69.0], rng.uniform(-20, 140, 30)])
num("freqs", freqs)
num("pitch", pitch)
with np.errstate(divide="ignore"):
    num("hz_to_midi", librosa.hz_to_midi(freqs))
    num("midi_to_hz", librosa.midi_to_hz(pitch))
    for htk in BOOLS:
        num(f"hz_to_mel_{int(htk)}", librosa.hz_to_mel(freqs, htk=htk))
        num(f"mel_to_hz_{int(htk)}", librosa.mel_to_hz(pitch, htk=htk))
    for i, (tuning, bpo) in enumerate([(0.0, 12), (-0.3, 36)]):
        kw = dict(tuning=tuning, bins_per_octave=bpo)
        num(f"hz_to_octs_{i}", librosa.hz_to_octs(freqs, **kw))
        num(f"octs_to_hz_{i}", librosa.octs_to_hz(pitch / 12, **kw))
        num(f"A4_to_tuning_{i}", librosa.A4_to_tuning(freqs, bins_per_octave=bpo))
        num(f"tuning_to_A4_{i}", librosa.tuning_to_A4(pitch / 12, bins_per_octave=bpo))
        num(f"cqt_frequencies_{i}", librosa.cqt_frequencies(40, fmin="C#1+20", **kw))
    for kind in "ABCDZ":
        f = getattr(librosa, kind + "_weighting")
        num(f"weighting_{kind}", f(freqs))
        num(f"weighting_{kind}_none", f(freqs, min_db=None))
        num(f"weighting_{kind}_10", f(freqs, min_db=10))
    num("weighting_multi", librosa.multi_frequency_weighting(freqs))
    num("weighting_multi_bd", librosa.multi_frequency_weighting(freqs, kinds="bDz", min_db=-20))

# Frequency grids
num("fft_frequencies_0", librosa.fft_frequencies())
num("fft_frequencies_1", librosa.fft_frequencies(sr=16000, n_fft=513))
num("mel_frequencies_0", librosa.mel_frequencies())
num("mel_frequencies_1", librosa.mel_frequencies(40, fmin="A2", fmax=8000.0, htk=True))
num("mel_frequencies_2", librosa.mel_frequencies(1, fmin=300.0))
num("tempo_frequencies_0", librosa.tempo_frequencies(50))
num("tempo_frequencies_1", librosa.tempo_frequencies(1, hop_length=256, sr=44100))
num("fourier_tempo_0", librosa.fourier_tempo_frequencies())
num("fourier_tempo_1", librosa.fourier_tempo_frequencies(sr=44100, win_length=101, hop_length=256))

# Notes
notes = [
    letter + acc + octave + cents
    for letter in "CDEFGABcdefgab"
    for acc in ("", "#", "b", "!", "♯", "♭", "𝄪", "𝄫", "♮", "##b", "bb#♮𝄪")
    for octave, cents in (("", ""), ("4", ""), ("-1", "+25"), ("+10", "-50"), ("3", "+50"), ("12", "-7"))
]
notes += ["C+50", "C007", "A-0", "", "n", "H4", "4", "C4+", "C4.5", "C 4", "Cn4", "C4+20+3", "♯", "C#4b", " C", "Cx"]
table("notes", [([n], lambda n=n: [
    repr(float(librosa.note_to_midi(n))),
    repr(float(librosa.note_to_midi(n, round_midi=False))),
    repr(float(librosa.note_to_hz(n))),
    repr(float(librosa.note_to_hz(n, round_midi=True))),
]) for n in notes])

midi = np.concatenate([np.arange(-30, 141), rng.uniform(-30, 140, 60), np.arange(100) / 100 + 60,
                       [np.nan, np.inf, -np.inf]])
num("midi", midi)
rows = [([o, c, u, k], lambda o=o, c=c, u=u, k=k: librosa.midi_to_note(midi, octave=o, cents=c, unicode=u, key=k))
        for o, c, u in itertools.product(BOOLS, repeat=3) for k in ("C:maj", "Gb:min")]
table("midi_to_note", rows)
table("hz_to_note", [([c, k], lambda c=c, k=k: librosa.hz_to_note(freqs, cents=c, key=k))
                     for c in BOOLS for k in ("C:maj", "E:phr", "nope")])

# Keys
ACCS = ["", "#", "b", "##", "bb", "###", "bbbb", "♯", "♭", "𝄪", "𝄫", "♮n", "!#♯"]
SCALES = ["maj", "min", "ion", "dor", "phr", "lyd", "mix", "aeo", "loc"]
LONG = ["major", "minor", "ionian", "dorian", "phryg", "phrygian", "lydian", "mixolyd", "mixolydian", "aeol",
        "aeolian", "locr", "locrian"]
keys = [f"{t}{a}:{s}" for t in "CDEFGAB" for a in ACCS for s in SCALES]
keys += [f"{t}:{s}" for t in ("e", "Bb") for s in LONG]
keys += ["not a key", "C", "C:", ":maj", "C4:maj", "C+5:maj", "H:maj", "C:Maj", "C:phrian", "C:mixian", "C:majo",
         "C:maj ", "C:min:maj", ""]
table("key_to_degrees", [([k], lambda k=k: librosa.key_to_degrees(k)) for k in keys])
table("key_to_notes", [([k, u, n], lambda k=k, u=u, n=n: librosa.key_to_notes(k, unicode=u, natural=n))
                       for k in keys for u, n in ((True, False), (False, True))])
some = [k for k in keys if k[1:2] in ":#b"][::5]
table("key_to_notes_more", [([k, u, u], lambda k=k, u=u: librosa.key_to_notes(k, unicode=u, natural=u))
                            for k in some for u in BOOLS])

# Thaats and melas
thaats = librosa.list_thaat()
table("thaat", [([t], lambda t=t: librosa.thaat_to_degrees(t)) for t in [*thaats, "BiLaval", "nope"]])
melas = librosa.list_mela()
table("mela", [([k, v], lambda k=k: librosa.mela_to_degrees(k)) for k, v in melas.items()])
table("mela_to_svara", [([m, a, u], lambda m=m, a=a, u=u: librosa.mela_to_svara(m, abbr=a, unicode=u))
                        for m in range(0, 74) for a in BOOLS for u in BOOLS])

# Svaras
flags = list(itertools.product(BOOLS, repeat=3))
svara = np.concatenate([np.arange(40.0, 100.0), [59.5, 60.5, 71.5, 47.49, np.nan, np.inf]])
num("svara_midi", svara)
kw = [dict(abbr=a, octave=o, unicode=u) for a, o, u in flags]
few = ["C4", "D#5", "Eb3+40", "", "B2"]
table("svara_h", [([w, *f], lambda w=w, k=k: {
    "midi": lambda: librosa.midi_to_svara_h(svara, Sa=60, **k),
    "hz": lambda: librosa.hz_to_svara_h(freqs, Sa=440, **k),
    "note": lambda: librosa.note_to_svara_h(few, Sa="C4+20", **k),
}[w]()) for w in ("midi", "hz", "note") for f, k in zip(flags, kw)])
table("svara_c", [([w, m, *f], lambda w=w, m=m, k=k: {
    "midi": lambda: librosa.midi_to_svara_c(svara, Sa=60, mela=m, **k),
    "hz": lambda: librosa.hz_to_svara_c(freqs, Sa=440, mela=m, **k),
    "note": lambda: librosa.note_to_svara_c(few, Sa="C4+20", mela=m, **k),
}[w]()) for w in ("midi", "hz", "note") for m in (1, 36, 72) for f, k in zip(flags, kw)])

table("svara_c_melas", [([m, a], lambda m=m, a=a: librosa.midi_to_svara_c(
    np.arange(49.5, 61), Sa=61.2, mela=m, abbr=a, unicode=a)) for m in range(1, 73) for a in BOOLS])

# Functional Just System
table("fifths", [([n, f, u], lambda n=n, f=f, u=u: librosa.fifths_to_note(unison=n, fifths=f, unicode=u))
                 for n in ("C", "F#", "bb4+3", "Dn𝄫", "x", "") for f in range(-22, 23) for u in BOOLS])
ratios = np.array(sorted(INTERVALS))
num("ratios", ratios)
num("factors", [[INTERVALS[r].get(p, 0) for p in (2, 3, 5, 7, 11, 13, 17, 19, 23)] for r in ratios])
table("fjs", [([n, s, u], lambda n=n, s=s, u=u: librosa.interval_to_fjs(ratios * s, unison=n, unicode=u))
              for n in ("C", "Eb") for s in (1, 4, 0.125) for u in BOOLS])
table("fjs_bad", [([x], lambda x=x: librosa.interval_to_fjs(x)) for x in (0.0, -1.0, 1.0001, 1.0594630943592953)])
table("fjs_tight", [([t], lambda t=t: librosa.interval_to_fjs(ratios[:40], tolerance=t))
                    for t in (1.0, 1.001, 0.99, 1.1)])
table("hz_to_fjs", [([a, u], lambda a=a, u=u: librosa.hz_to_fjs(66 * np.array([5 / 4, 1, 3 / 2, 7 / 4, 3]), unicode=u, **[
    {}, {"fmin": 66}, {"fmin": 33, "unison": "Ab"}, {"unison": "F♯"}, {"fmin": 50}][a])) for a in range(5) for u in BOOLS])

# Interval sets
PRIMES = [[3], [3, 5], [3, 5, 7], [5, 11, 13, 23]]
for sort in BOOLS:
    s = int(sort)
    for n in (1, 7, 12, 53):
        num(f"pythagorean_{n}_{s}", librosa.pythagorean_intervals(bins_per_octave=n, sort=sort))
        facs = librosa.pythagorean_intervals(bins_per_octave=n, sort=sort, return_factors=True)
        num(f"pythagorean_factors_{n}_{s}", [[f[2], f[3]] for f in facs])
        for i, primes in enumerate(PRIMES):
            num(f"plimit_{i}_{n}_{s}", librosa.plimit_intervals(primes=primes, bins_per_octave=n, sort=sort))
            facs = librosa.plimit_intervals(primes=primes, bins_per_octave=n, sort=sort, return_factors=True)
            num(f"plimit_factors_{i}_{n}_{s}", [[f.get(p, 0) for p in [2, *primes]] for f in facs])
    for i, kind in enumerate(["equal", "pythagorean", "ji3", "ji5", "ji7", [1, 4 / 3, 3 / 2, 5 / 4]]):
        num(f"interval_frequencies_{i}_{s}", librosa.interval_frequencies(
            40, fmin="A1", intervals=kind, bins_per_octave=15, tuning=0.25, sort=sort))
    for i, kind in enumerate(("equal", "pythagorean", "ji3", "ji5", "ji7")):
        num(f"interval_frequencies_31_{i}_{s}", librosa.interval_frequencies(
            70, fmin=32.7, intervals=kind, bins_per_octave=31, tuning=-0.4, sort=sort))
