import numpy as np
import librosa
import scipy.signal

class CPUFeatureExtractor:
    def __init__(self, sample_rate=16000, win_length_ms=25, hop_length_ms=10):
        """
        Extracts ALL 10 handcrafted features defined in the Shared Framework.
        Runs on CPU using numpy, librosa, and scipy. Designed for SVM/GMM.
        """
        self.sr = sample_rate
        # Convert ms to exact sample counts
        self.win_length = int(sample_rate * (win_length_ms / 1000.0)) # 400 samples
        self.hop_length = int(sample_rate * (hop_length_ms / 1000.0)) # 160 samples
        self.n_fft = 512 # Next power of 2 above 400 for optimal FFT

    def extract_features(self, waveform):
        """
        Pass a 1D numpy audio array in, get a dictionary of all features out.
        """
        # Ensure waveform is 1D numpy array
        y = np.squeeze(waveform)
        duration_sec = len(y) / self.sr
        
        # Dictionary to store frame-level and utterance-level results
        features = {}

        # ==========================================
        # 1. & 2. Log-Mel Filterbanks & MFCCs (+ Deltas)
        # ==========================================
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=self.sr, n_fft=self.n_fft, 
            hop_length=self.hop_length, win_length=self.win_length, n_mels=80
        )
        log_mel = librosa.power_to_db(mel_spec, ref=np.max) # Shape: (80, frames)
        features['log_mel_frames'] = log_mel
        
        mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=40)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        mfcc_120 = np.vstack([mfcc, mfcc_delta, mfcc_delta2]) # Shape: (120, frames)
        features['mfcc_120_frames'] = mfcc_120

        # ==========================================
        # 3. Zero-Crossing Rate (ZCR)
        # ==========================================
        zcr = librosa.feature.zero_crossing_rate(
            y=y, frame_length=self.win_length, hop_length=self.hop_length
        )
        features['zcr_frames'] = zcr

        # ==========================================
        # 4. Spectral Centroid
        # ==========================================
        centroid = librosa.feature.spectral_centroid(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length
        )
        features['centroid_frames'] = centroid

        # ==========================================
        # 5. Spectral Rolloff (85% threshold)
        # ==========================================
        rolloff = librosa.feature.spectral_rolloff(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length, 
            win_length=self.win_length, roll_percent=0.85
        )
        features['rolloff_frames'] = rolloff

        # ==========================================
        # 6. Pitch / F0 Estimate (YIN)
        # ==========================================
        # fmin=80 ensures no warnings at 25ms frame length
        f0 = librosa.yin(
            y=y, fmin=80, fmax=500, sr=self.sr, 
            frame_length=self.win_length, hop_length=self.hop_length
        )
        f0[np.isnan(f0)] = 0.0
        f0 = f0.reshape(1, -1)
        features['f0_frames'] = f0

        # ==========================================
        # 7. Energy Envelope (RMS)
        # ==========================================
        rms = librosa.feature.rms(
            y=y, frame_length=self.win_length, hop_length=self.hop_length
        )
        features['rms_frames'] = rms

        # ==========================================
        # 8. Spectral Flux
        # ==========================================
        mag_spec = np.abs(librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length))
        flux = np.maximum(0, np.diff(mag_spec, axis=1))
        flux = np.pad(flux, ((0, 0), (1, 0)), mode='constant')
        flux_sum = np.sum(flux, axis=0, keepdims=True)
        features['flux_frames'] = flux_sum

        # ==========================================
        # 9. Speaking Rate (Syllable Rate)
        # ==========================================
        min_peak_dist_frames = int((0.15 * self.sr) / self.hop_length)
        peaks, _ = scipy.signal.find_peaks(rms[0], distance=min_peak_dist_frames, prominence=np.max(rms)*0.1)
        speaking_rate = len(peaks) / duration_sec if duration_sec > 0 else 0
        features['speaking_rate_utt'] = speaking_rate

        # ==========================================
        # 10. Pause Rate & Mean Pause Duration
        # ==========================================
        vad_threshold = np.max(rms) * 0.1
        is_silence = (rms[0] < vad_threshold).astype(int)
        
        silence_diff = np.diff(np.concatenate(([0], is_silence, [0])))
        silence_starts = np.where(silence_diff == 1)[0]
        silence_ends = np.where(silence_diff == -1)[0]
        
        pause_durations_sec = (silence_ends - silence_starts) * (self.hop_length / self.sr)
        valid_pauses = pause_durations_sec[pause_durations_sec > 0.1]
        
        pause_rate = len(valid_pauses) / duration_sec if duration_sec > 0 else 0
        mean_pause_duration = np.mean(valid_pauses) if len(valid_pauses) > 0 else 0.0
        
        features['pause_rate_utt'] = pause_rate
        features['mean_pause_duration_utt'] = mean_pause_duration

        # ==========================================
        # AGGREGATION: Create SVM/GMM 1D Feature Vector
        # ==========================================
        utterance_vector = np.concatenate([
            np.mean(mfcc_120, axis=1),      # 120 dims
            np.mean(zcr, axis=1),           # 1 dim
            np.mean(centroid, axis=1),      # 1 dim
            np.mean(rolloff, axis=1),       # 1 dim
            np.mean(flux_sum, axis=1),      # 1 dim
            np.mean(f0, axis=1),            # 1 dim
            np.mean(rms, axis=1),           # 1 dim
            np.array([speaking_rate]),      # 1 dim
            np.array([pause_rate]),         # 1 dim
            np.array([mean_pause_duration]) # 1 dim
        ]) # Total: 129 Dimensions
        
        features['svm_utterance_vector'] = utterance_vector

        return features

if __name__ == "__main__":
    import time
    print("--- Testing CPU Feature Extractor ---")
    extractor = CPUFeatureExtractor()
    dummy_audio = np.random.randn(16000 * 3) # 3 seconds
    start = time.time()
    extracted = extractor.extract_features(dummy_audio)
    print(f"Extraction Time: {time.time() - start:.4f} seconds")
    print(f"Vector Shape: {extracted['svm_utterance_vector'].shape} ready for Scikit-Learn!")