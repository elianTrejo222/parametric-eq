import numpy as np

class Biquad:

    
    def __init__(self, b, a):
        self.b = np.array(b, dtype=float)
        self.a = np.array(a, dtype=float)
        
        self.b /= a[0]
        self.a /= a[0]
        
        self.z1 = 0.0
        self.z2 = 0.0
        
            
    def reset(self):
        self.z1 = 0.0
        self.z2 = 0.0
        
    def process_sample(self, x):
        #x = audio in, y = audio out   
        #DF2T
        y = self.b[0] * x + self.z1
        self.z1 = self.b[1] * x - self.a[1] * y + self.z2
        self.z2 = self.b[2] * x - self.a[2] * y

        return y    
        
    def process(self, block):
        processed_audio = np.zeros_like(block)
        
        for n in range(len(block)):
            processed_audio[n] = self.process_sample(block[n])
        
        return processed_audio
    
    