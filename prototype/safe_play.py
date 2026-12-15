import numpy as np
import sounddevice as sd

def safe_play(audio_signal, sample_rate, volume = 0.3):
    #check for NaN or Inf values in the audio_signal   
    audio_signal = np.asarray(audio_signal, dtype=np.float64)
    if not np.isfinite(audio_signal).all():
        raise ValueError("Audio signal contains NaN or Inf values.")

    #clipping the signal, and reducing the volume 
    audio_out = np.clip(audio_signal, -1.0, 1.0) * volume
    sd.play(audio_out, sample_rate)
    sd.wait()

if __name__ == "__main__":
    sr = 44100
    t = np.arange(sr) / sr
    tone = 0.2 * np.sin(2 * np.pi * 440 * t)   # quiet 440 Hz, 1 second
    safe_play(tone, sr)

    bad = tone.copy()
    bad[100] = np.nan
    try:
        safe_play(bad, sr)
    except ValueError as e:
        print("caught:", e)
    

