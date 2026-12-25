"""Writes fixtures/<name>.npy, which librosa.testkit reads."""
import os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures")

def save(name, value):
    path = os.path.join(ROOT, name + ".npy")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, np.ascontiguousarray(value) if np.ndim(value) else np.asarray(value))
