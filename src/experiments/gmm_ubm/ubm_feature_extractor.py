import numpy as np
import librosa
import torch
import torchcrepe
from sklearn.preprocessing import StandardScaler

class UBMFeatureExtractor:
    def __init__(self, sample_rate=16000, win_length_ms=25, hop_length_ms=10):
        """
        Extracts the 209-dimensional 'Mega-Vector' specifically requested by the PDF:
        120 MFCCs + 80 Log-Filterbanks + 7 Spectral Contrast + 1 Pitch (CREPE) + 1 ZCR.
        Applies VAD and CMVN.
        """
        self.sr = sample_rate
        self.win_length = int(sample_rate * (win_length_ms / 1000.0))
        self.hop_length = int(sample_rate * (hop_length_ms / 1000.0))
        self.n_fft = 512
        
        # Check for GPU to accelerate CREPE
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def extract_gmm_features(self, waveform):
        """Returns shape: (Frames, 209)"""
        y = np.squeeze(waveform)
        
        # ---------------------------------------------------------
        # 1. MFCCs + Deltas (120 Dims) & Log-Filterbanks (80 Dims)
        # ---------------------------------------------------------
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, 
            hop_length=self.hop_length, win_length=self.win_length, n_mels=80
        )
        log_mel = librosa.power_to_db(mel_spec, ref=np.max) # Shape: (80, Frames)
        
        mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=40)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        mfcc_120 = np.vstack([mfcc, mfcc_delta, mfcc_delta2]) # Shape: (120, Frames)
        
        # ---------------------------------------------------------
        # 2. Spectral Contrast (7 Dims)
        # ---------------------------------------------------------
        contrast = librosa.feature.spectral_contrast(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length
        ) # Shape: (7, Frames)
        
        # ---------------------------------------------------------
        # 3. Zero-Crossing Rate (1 Dim)
        # ---------------------------------------------------------
        zcr = librosa.feature.zero_crossing_rate(
            y=y, frame_length=self.win_length, hop_length=self.hop_length
        ) # Shape: (1, Frames)
        
        # ---------------------------------------------------------
        # 4. CREPE Pitch Tracker (1 Dim) - Runs on GPU
        # ---------------------------------------------------------
        # We use the 'tiny' model for extreme speed while maintaining high accuracy
        audio_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(0).to(self.device)
        pitch_tensor = torchcrepe.predict(
            audio_tensor, self.sr, self.hop_length, fmin=50, fmax=500, model='tiny', device=self.device
        )
        pitch = pitch_tensor.squeeze(0).cpu().numpy().reshape(1, -1) # Shape: (1, Frames)
        
        # ---------------------------------------------------------
        # 5. Alignment and Fusion
        # ---------------------------------------------------------
        # Different algorithms might be off by 1 or 2 frames due to padding. We align them perfectly.
        min_frames = min(mfcc_120.shape[1], log_mel.shape[1], contrast.shape[1], zcr.shape[1], pitch.shape[1])
        
        mega_vector = np.vstack([
            mfcc_120[:, :min_frames],
            log_mel[:, :min_frames],
            contrast[:, :min_frames],
            pitch[:, :min_frames],
            zcr[:, :min_frames]
        ]).T # Transpose to (Frames, 209)
        
        # ---------------------------------------------------------
        # 6. VAD (Voice Activity Detection)
        # ---------------------------------------------------------
        rms = librosa.feature.rms(y=y, frame_length=self.win_length, hop_length=self.hop_length)[0][:min_frames]
        threshold = np.max(rms) * 0.05
        vad_mask = rms > threshold
        speech_frames = mega_vector[vad_mask]
        
        if len(speech_frames) == 0:
            speech_frames = mega_vector # Fallback if audio is entirely quiet
            
        # ---------------------------------------------------------
        # 7. CMVN (Cepstral Mean and Variance Normalization)
        # ---------------------------------------------------------
        scaler = StandardScaler()
        normalized_speech_frames = scaler.fit_transform(speech_frames)
        
        return normalized_speech_frames