"""Approximate drum submixes for listening, not isolated session tracks."""

import numpy as np


def _activity(magnitude, frequencies):
    """Combine sustained energy and recent attacks in a few broad bands."""
    flux = np.maximum(magnitude - np.roll(magnitude, 2, axis=0), 0)
    flux[:2] = 0

    def band(low, high):
        a, b = np.searchsorted(frequencies, [low, high])
        level = np.linalg.norm(magnitude[:, a:b], axis=1)
        attack = np.linalg.norm(flux[:, a:b], axis=1)
        # Keep the initial click with the following body of the hit.
        envelope = np.convolve(attack, [0.2, 0.65, 1, 0.82, 0.58, 0.32, 0.15], "same")
        return level + 0.5 * envelope

    low = band(25, 130)
    body = band(150, 400)
    rattle = band(450, 4000)
    treble = band(6200, 17500)
    air = band(9900, 18000)
    kick = np.maximum(low - 0.16 * body, 0.03 * low)
    snare = np.maximum(0.8 * body - 0.11 * low, 0) + rattle
    # Upper treble still signals a cymbal when a loud snare fires with it.
    hats = np.maximum(0.55 * treble + 0.75 * air - 0.45 * snare, 0.05 * treble)
    return [v[:, None].astype(np.float32) for v in (kick, snare, hats)]


def split_drums(audio, sr=44100):
    """Return phase-aligned float32 kick, snare and hats estimates for stereo audio.

    Toms, cymbals and other percussion follow the most similar group. Identical
    soft masks on left and right preserve the stereo image. The three outputs
    sum to the input, including any bleed from the preceding drum separation.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 2:
        raise ValueError("audio must have shape (2, samples)")
    if sr <= 0:
        raise ValueError("sr must be positive")
    n = x.shape[1]
    kick = np.zeros_like(x, order="C")
    hats = np.zeros_like(kick)
    if not n or not np.any(x):
        return {"kick": kick, "snare": x.copy(), "hats": hats}

    size = 4 * max(8, round(512 * sr / 44100))
    hop = size // 4
    window = np.hanning(size + 1)[:-1].astype(np.float32)
    f = np.fft.rfftfreq(size, 1 / sr).astype(np.float32)
    # Frequency priors let a kick retain its beater and a snare retain its
    # high-frequency wires when there is little evidence of simultaneous hats.
    low_pass = 1 / (1 + (f / 145) ** 6)
    high_pass = 1 - 1 / (1 + (f / 5350) ** 5)
    kick_shape = 1.9 * low_pass + 0.16 / (1 + (f / 350) ** 3) + 0.04 * (1 - high_pass)
    snare_shape = (1 - 0.96 * low_pass) * (1 - 0.57 * high_pass)
    hat_shape = 2.6 * high_pass + 0.018 * (1 - 1 / (1 + (f / 800) ** 4))

    # Analyze bounded batches with look-behind and look-ahead for the flux
    # envelope. Only the central frames contribute to overlap-add.
    frames = (n + hop - 1) // hop + 3
    context = 6
    for start in range(0, frames, 256):
        count = min(256, frames - start)
        left = (start - 3 - context) * hop
        right = (start + count + context) * hop
        block = x[:, max(0, left):min(n, right)]
        block = np.pad(block, ((0, 0), (max(0, -left), max(0, right - n))))
        slices = np.lib.stride_tricks.sliding_window_view(block, size, axis=1)[:, ::hop]
        spectrum = np.fft.rfft(slices * window, axis=-1)
        magnitude = np.sqrt(np.sum(np.abs(spectrum) ** 2, axis=0))
        k, s, h = _activity(magnitude, f)
        central = slice(context, context + count)
        spectrum = spectrum[:, central]
        kw = k[central] * kick_shape
        hw = h[central] * hat_shape
        total = kw + hw + s[central] * snare_shape + 1e-30

        for weight, output in ((kw, kick), (hw, hats)):
            time = np.fft.irfft(spectrum * (weight / total), n=size, axis=-1)
            # Four periodic Hann windows overlap, with squared sum 1.5.
            time *= window / 1.5
            for quarter in range(4):
                offset = (start - 3 + quarter) * hop
                chunk = time[:, :, quarter * hop:(quarter + 1) * hop].reshape(2, -1)
                a, b = max(0, offset), min(n, offset + chunk.shape[1])
                if b > a:
                    output[:, a:b] += chunk[:, a - offset:b - offset]

    snare = np.subtract(x, kick)
    snare -= hats
    return {"kick": kick, "snare": snare, "hats": hats}
