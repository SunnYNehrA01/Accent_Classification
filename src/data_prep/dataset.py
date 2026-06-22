import torch
import torchaudio
import pandas as pd
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch.nn.functional as F

# Import the core engine we built in Step 1
from .quantizer import apply_quantization
from .samplers import get_balanced_sampler

class TIMITDataset(Dataset):
    def __init__(self, csv_path, usage='train', scheme=6, bit_depth=16, filter_sa=False):
        """
        The PyTorch Dataset for TIMIT.
        
        Args:
            csv_path (str): Path to timit_utterances.csv
            usage (str): 'train' or 'test'
            scheme (int): The quantization scheme (1-6). Default is 6 (clean).
            bit_depth (int): The bit depth (1, 2, 4, 8, 16).
            filter_sa (bool): If True, removes the identical 'SA' sentences.
        """
        self.df = pd.read_csv(csv_path)
        
        # 1. Filter by Train or Test
        self.df = self.df[self.df['usage'] == usage].reset_index(drop=True)
        
        # 2. (Optional) Filter out the identical SA sentences if requested
        if filter_sa:
            self.df = self.df[self.df['sentence_type'] != 'sa'].reset_index(drop=True)
            
        self.scheme = scheme
        self.bit_depth = bit_depth
        
        # 3. Create a dictionary to translate 'dr1'-'dr8' into numbers 0-7
        self.dialect_labels = sorted(self.df['dialect_region'].unique())
        self.label_to_id = {dr: i for i, dr in enumerate(self.dialect_labels)}
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # 1. Get file path and label from CSV
        row = self.df.iloc[idx]
        wav_path = row['wav_path']
        label_str = row['dialect_region']
        label_id = self.label_to_id[label_str]
        
        # 2. Load the 16-bit audio into memory using torchaudio
        # torchaudio returns (waveform, sample_rate)
        waveform, sr = torchaudio.load(wav_path)
        
        # Ensure it is mono (TIMIT is natively mono, but this is a safe fallback)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # 3. APPLY ON-THE-FLY QUANTIZATION
        # We pass it through our engine from Step 1
        quantized_waveform = apply_quantization(waveform, self.scheme, self.bit_depth)
        
        # We also return the paths to the phonemes and words so we can use them later in Exp 3.3
        return {
            'audio': quantized_waveform,
            'label': torch.tensor(label_id, dtype=torch.long),
            'speaker_id': row['speaker_id'],
            'phn_path': row['phn_path'],
            'wrd_path': row['wrd_path']
        }

def collate_fn_pad(batch):
    """
    Because sentences are different lengths (e.g., 2 seconds vs 4 seconds),
    we must pad them with zeros so they form a perfect rectangle (tensor) for the GPU.
    """
    audios = [item['audio'].squeeze(0) for item in batch]
    labels = [item['label'] for item in batch]
    
    # Find the longest audio clip in this specific batch
    max_len = max([audio.size(0) for audio in audios])
    
    padded_audios = []
    for audio in audios:
        # Pad with zeros at the end to match max_len
        pad_amount = max_len - audio.size(0)
        padded_audio = F.pad(audio, (0, pad_amount), 'constant', 0.0)
        padded_audios.append(padded_audio)
        
    return {
        'audio': torch.stack(padded_audios).unsqueeze(1), # Shape: (Batch, 1, Time)
        'label': torch.stack(labels),
        'speaker_ids': [item['speaker_id'] for item in batch],
        'phn_paths': [item['phn_path'] for item in batch]
    }

def create_dataloaders(csv_path, batch_size=32, scheme=6, bit_depth=16, filter_sa=False):
    """
    The master function you will call in your training scripts.
    """
    # Create the Datasets
    train_dataset = TIMITDataset(csv_path, usage='train', scheme=scheme, bit_depth=bit_depth, filter_sa=filter_sa)
    test_dataset = TIMITDataset(csv_path, usage='test', scheme=scheme, bit_depth=bit_depth, filter_sa=False)
    
    # Create the Balanced Sampler for Training only
    train_sampler = get_balanced_sampler(train_dataset)
    
    # Create the DataLoaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        sampler=train_sampler, # Use the bouncer!
        collate_fn=collate_fn_pad
    )
    
    # Test loader doesn't need balancing, we want to test on the real-world distribution
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        collate_fn=collate_fn_pad
    )
    
    return train_loader, test_loader