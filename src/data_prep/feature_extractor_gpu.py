import torch
import torch.nn as nn
import torchaudio
import time

class GPUFeatureExtractor(nn.Module):
    def __init__(self, sample_rate=16000, n_mfcc=40, n_mels=80, win_length_ms=25, hop_length_ms=10):
        """
        A pure PyTorch feature extractor designed to live on the NVIDIA GPU.
        Extracts 120-dim MFCCs (Base + Delta + Delta-Delta) and 1-dim ZCR.
        Designed for ECAPA-TDNN and Deep Learning models.
        """
        super().__init__()
        
        # Convert milliseconds to exact sample counts (16kHz * 0.025 = 400)
        self.win_length = int(sample_rate * (win_length_ms / 1000.0))
        self.hop_length = int(sample_rate * (hop_length_ms / 1000.0))
        
        # 1. torchaudio MFCC Transform (runs natively on GPU)
        self.mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                'n_mels': n_mels,
                'n_fft': 512,
                'win_length': self.win_length,
                'hop_length': self.hop_length,
                'center': False # Ensures MFCC frames match ZCR frames exactly
            }
        )
        
        # 2. torchaudio Delta Transform
        self.delta_transform = torchaudio.transforms.ComputeDeltas()

    def compute_zcr_gpu(self, waveform):
        """
        Calculates Zero-Crossing Rate using lightning-fast GPU matrix math.
        Crucial for 1-bit quantization analysis.
        """
        # Step 1: Chop the audio into overlapping 25ms windows
        frames = waveform.unfold(dimension=-1, size=self.win_length, step=self.hop_length)
        
        # Step 2: Get the sign of the wave (+1.0 or -1.0)
        sign_frames = torch.sign(frames)
        
        # Step 3: Find where the sign changes
        diffs = torch.abs(sign_frames[:, :, :, 1:] - sign_frames[:, :, :, :-1])
        
        # Step 4: Sum the changes and divide by 2 to get total crosses per frame
        zcr = torch.sum(diffs, dim=-1) / (2.0 * self.win_length)
        
        return zcr # Shape: (Batch, 1, Frames)

    def forward(self, waveform):
        """
        Pass a batch of raw audio tensors in, get AI-ready features out.
        Args:
            waveform: Tensor of shape (Batch, 1, Time)
        """
        # -- MFCC Pipeline --
        mfcc = self.mfcc_transform(waveform)              # Shape: (Batch, 1, 40, Frames)
        mfcc = mfcc.squeeze(1)                            # Shape: (Batch, 40, Frames)
        
        delta = self.delta_transform(mfcc)                # Shape: (Batch, 40, Frames)
        delta_delta = self.delta_transform(delta)         # Shape: (Batch, 40, Frames)
        
        mfcc_120 = torch.cat([mfcc, delta, delta_delta], dim=1) 
        
        # -- Zero-Crossing Rate Pipeline --
        zcr = self.compute_zcr_gpu(waveform)              # Shape: (Batch, 1, Frames)
        zcr = zcr.squeeze(1).unsqueeze(1)                 # Shape: (Batch, 1, Frames)
        
        # -- Alignment --
        min_frames = min(mfcc_120.size(-1), zcr.size(-1))
        mfcc_120 = mfcc_120[..., :min_frames]
        zcr = zcr[..., :min_frames]
        
        # -- Final Stack --
        # Combine 120 MFCC dims + 1 ZCR dim = 121 total feature dimensions
        final_features = torch.cat([mfcc_120, zcr], dim=1) 
        
        return final_features

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Testing GPU Feature Extractor on: {device} ---")
    
    extractor = GPUFeatureExtractor().to(device)
    
    # Simulate a batch of 32 audio files, each 3 seconds long
    batch_size = 32
    audio_length = 16000 * 3
    dummy_audio = torch.rand(batch_size, 1, audio_length).to(device)
    
    # Warmup run
    _ = extractor(dummy_audio)
    
    # Timed run
    if device.type == "cuda": torch.cuda.synchronize()
    start = time.time()
    
    features = extractor(dummy_audio)
    
    if device.type == "cuda": torch.cuda.synchronize()
    gpu_time = time.time() - start
    
    print(f"Input Shape: {dummy_audio.shape}")
    print(f"Output Feature Shape: {features.shape} (Batch, Features, Frames)")
    print(f"Processed 32 audio files in {gpu_time:.4f} seconds!")