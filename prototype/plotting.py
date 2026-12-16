import numpy as np
from audio_io import gain_to_db

def plot_spectrum(x, sr, ax, label=None):
    mags = 2 * np.abs(np.fft.rfft(x)) / len(x)
    freqs = np.fft.rfftfreq(len(x), 1/sr)
    ax.semilogx(freqs[1:], gain_to_db(mags[1:] + 1e-12), linewidth=0.7, label=label)
    ax.set_xlim(20, sr / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, which="both", alpha=0.3)
    return freqs, mags

