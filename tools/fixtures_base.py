"""Fixtures for base/: run with the Python librosa environment."""
import numpy as np
from fixture import save

rng = np.random.default_rng(0)
for n in (1, 2, 3, 7, 16, 100, 1024, 1000, 1009):
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    save(f"base/fft_in_{n}", x)
    save(f"base/fft_out_{n}", np.fft.fft(x))
    save(f"base/ifft_out_{n}", np.fft.ifft(x))
    save(f"base/rfft_out_{n}", np.fft.rfft(x.real))
    save(f"base/irfft_out_{n}", np.fft.irfft(np.fft.rfft(x.real), n=n))
save("base/ints", np.arange(-3, 3, dtype=np.int16).reshape(2, 3))
