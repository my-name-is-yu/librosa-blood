# Porting rules

This package ports Python `librosa` 1.1.0 to Blood 0.0.22. The Python source is the specification:
port what the code does, not what you remember of it.

## Shape of the port

- **Names.** `librosa.stft` in Python is `librosa.stft` here; `librosa.feature.mfcc` is
  `librosa.feature.mfcc`. Everything Python re-exports at the top level from `core` lives in
  `namespace librosa`. SciPy and NumPy routines librosa relies on live in `librosa.signal` (windows,
  IIR filters, resampling) and `librosa.linalg` (decompositions, solvers).
- **Data.** Everything is `f64`: `librosa.Array`, `librosa.CArray`, `librosa.Complex` from
  `base/array.blood`. Axis order is NumPy's. Where Python accepts `(..., n)` accept any leading axes.
  Take plain slices (`[f64]`) only for inputs that are inherently one-dimensional.
- **Keyword arguments** become one options struct, passed last, with Python's names and defaults:
  `pub struct StftOptions { pub n_fft: u64 = 2048, pub hop_length: Option<u64> = .None, .. }`, called
  `librosa.stft(y, .{ hop_length: .Some(512) })`. A single optional argument may be a default parameter.
  Labelled arguments always build a struct, so a function cannot take two defaulted labels.
- **Python strings that pick a mode** become enums. **`None`** becomes `Option`. An argument that is
  "array or something to compute it from" (`y=None, S=None`) becomes an enum or two functions.
- **Callables** become closure parameters or enums of the choices librosa documents.
- **Errors.** Bad arguments `fail librosa.Error.Parameter { message }` where Python raises
  `ParameterError`; do not trap on user input. Unported behaviour fails `.Unsupported`; never return
  an approximation silently.
- **Randomness** takes an explicit `seed: u64`.
- Dropped on purpose: caching, warnings, deprecated arguments, dtype arguments, axis arguments when
  only the last axis makes sense (keep them where librosa's own code uses another axis).

## Private names

A name can be declared once per namespace, even when `priv`. Prefix private helpers in
`namespace librosa` with their file's stem: `priv fn spectrum_pad(..)`.

## Tests

Python is the oracle. `tools/fixtures_<area>.py` calls the Python library and `save`s inputs and
expected outputs under `fixtures/<area>/`; `tests/<area>_tests.blood` compares with
`librosa.testkit.diff(got, want, rtol, atol)`.

- Cover every public function, its main options, a multichannel input where supported, edge cases,
  and each documented error. Feed `float64` to Python so tolerances can stay near `1e-7`.
- Loosen a tolerance only for a reason you can name in a comment (Python computed in float32, or
  the algorithms differ). Never change a fixture or tolerance to hide a wrong result.
- Keep fixtures small: signals of a few thousand samples, at most about 400 KB per area.

## Style

`blood check`, `blood test` and `blood lint` must pass. Doc comments state what a function returns and
where it differs from Python; do not copy the Python docstrings. No comment that narrates the porting.
Preallocate, borrow slices, and hoist `a.data.view_of()` or `cols()` out of hot loops.
