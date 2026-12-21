import numpy as np

def rbj_intermediates(f0, Q, fs, gain_db=0.0):
    w0 = 2 * np.pi * f0 / fs
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2 * Q)
    A = 10 ** (gain_db / 40)
    
    return cos_w0, sin_w0, alpha, A


def lowpass(f0, Q, fs):
    
    cos_w0, _, alpha, _ = rbj_intermediates(f0, Q, fs)
    
    b = [(1 - cos_w0)/2, 1 - cos_w0, (1 - cos_w0)/2 ]
    a = [1 + alpha, -2 * cos_w0, 1 - alpha]
    
    return b,a

def highpass(f0, Q, fs):
    
    cos_w0, _, alpha, _ = rbj_intermediates(f0, Q, fs)
    
    b = [(1 + cos_w0)/2, -(1 + cos_w0), (1 + cos_w0)/2]
    a = [1 + alpha, -2 * cos_w0, 1 - alpha]
    
    return b,a

def peak(f0, Q, fs, gain_db):
    
    cos_w0, _, alpha, A = rbj_intermediates(f0, Q, fs, gain_db)
    
    b = [1 + alpha * A, -2 * cos_w0, 1 - alpha * A]
    a = [1 + (alpha / A), -2 * cos_w0, 1 - (alpha / A)]
    
    return b,a

def low_shelf(f0, Q, fs, gain_db):
    
    cos_w0, _, alpha, A = rbj_intermediates(f0, Q, fs, gain_db)
    
    b = [A * ((A + 1) - (A - 1) * cos_w0 + (2 * (np.sqrt(A)) * alpha)), 
         (2 * A) * ((A - 1) - (A + 1) * cos_w0),
         A * ((A + 1) - (A - 1) * cos_w0 - (2 * np.sqrt(A) * alpha))]
    a = [(A + 1) + (A - 1) * cos_w0 + (2 * np.sqrt(A)) * alpha,
         -2 * ((A - 1) + (A + 1) * cos_w0),
         (A + 1) + (A - 1) * cos_w0 - (2 * (np.sqrt(A)) * alpha)]
    
    return b,a

def high_shelf(f0, Q, fs, gain_db):
    
    cos_w0, _, alpha, A = rbj_intermediates(f0, Q, fs, gain_db)
    
    b = [A * ((A + 1) + (A - 1) * cos_w0 + (2 * (np.sqrt(A)) * alpha)), 
         (-2 * A) * ((A - 1) + (A + 1) * cos_w0),
         A * ((A + 1) + (A - 1) * cos_w0 - (2 * np.sqrt(A) * alpha))]
    a = [(A + 1) - (A - 1) * cos_w0 + (2 * np.sqrt(A)) * alpha,
         2 * ((A - 1) - (A + 1) * cos_w0),
         (A + 1) - (A - 1) * cos_w0 - (2 * (np.sqrt(A)) * alpha)]
    
    return b,a



