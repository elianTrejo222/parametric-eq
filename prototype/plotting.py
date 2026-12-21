import numpy as np
from audio_io import gain_to_db
from scipy.signal import freqz

def plot_spectrum(x, sr, ax, label=None):
    mags = 2 * np.abs(np.fft.rfft(x)) / len(x)
    freqs = np.fft.rfftfreq(len(x), 1/sr)
    ax.semilogx(freqs[1:], gain_to_db(mags[1:] + 1e-12), linewidth=0.7, label=label)
    ax.set_xlim(20, sr / 2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, which="both", alpha=0.3)
    return freqs, mags

def plot_response(b, a, fs, ax, label=None):
    worN=np.geomspace(20, 20000, 1000)
    
    w, h = freqz(b, a, worN, fs=fs)
    
    magnitude_db = gain_to_db(np.maximum(np.abs(h), 1e-12))
    
    ax.semilogx(w, magnitude_db, linewidth=0.7, label=label)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.grid(True, which="both", alpha = 0.3)
    ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
    ax.set_xticks(ticks, ["20", "50", "100", "200", "500", "1k", "2k", "5k", "10k", "20k"])
    ax.set_xlim(20, 20000) 
    
    return w, h
