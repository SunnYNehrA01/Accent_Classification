import numpy as np
import librosa
from sklearn.preprocessing import StandardScaler

class StanfordFeatureExtractor:
    def __init__(self, sample_rate=16000, win_length_ms=25, hop_length_ms=10):
        """
        Replicates the Stanford CS229 extraction strategy:
        Strictly 39-dimensional MFCCs (13 Base + Delta + Delta-Delta)
        Includes VAD to drop silence and CMVN (Scaling) to prevent singular matrices.
        """
        self.sr = sample_rate
        self.win_length = int(sample_rate * (win_length_ms / 1000.0))
        self.hop_length = int(sample_rate * (hop_length_ms / 1000.0))
        self.n_fft = 512

    def extract_features(self, waveform):
        """Returns shape: (Frames, 39)"""
        y = np.squeeze(waveform)
        
        # 1. Base 13 MFCCs (Not 40!)
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_fft=self.n_fft, 
                                    hop_length=self.hop_length, win_length=self.win_length, n_mfcc=13)
        
        # 2. Deltas and Delta-Deltas
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        # Shape becomes (39, Frames). We transpose to (Frames, 39)
        mfcc_39 = np.vstack([mfcc, mfcc_delta, mfcc_delta2]).T 
        
        # 3. Voice Activity Detection (VAD) to drop useless pauses
        rms = librosa.feature.rms(y=y, frame_length=self.win_length, hop_length=self.hop_length)[0]
        
        min_frames = min(mfcc_39.shape[0], len(rms))
        mfcc_39 = mfcc_39[:min_frames, :]
        rms = rms[:min_frames]
        
        threshold = np.max(rms) * 0.05
        vad_mask = rms > threshold
        speech_frames = mfcc_39[vad_mask]
        
        if len(speech_frames) == 0:
            speech_frames = mfcc_39 # Fallback
            
        # 4. Standard Scaling (What Stanford called "linearly scaling up the numbers")
        scaler = StandardScaler()
        normalized_frames = scaler.fit_transform(speech_frames)
        
        return normalized_frames