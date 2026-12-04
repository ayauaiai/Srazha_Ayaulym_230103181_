"""Stencil kernel shared by Tasks 2 and 3 so that their outputs match bit for bit."""
import hashlib

STEPS = 500


def initial_grid(seed, n):
    return bytearray(hashlib.shake_256(seed.encode()).digest(n))


def relax(window):
    """window = left ghost + cells + right ghost; returns the new cells."""
    out = [0] * (len(window) - 2)
    for i in range(1, len(window) - 1):
        l, r = window[i - 1], window[i + 1]
        out[i - 1] = (l + window[i] + r + (l ^ r) + 1) & 255
    return out


def bounds(n, p):
    return [(n * k // p, n * (k + 1) // p) for k in range(p)]
