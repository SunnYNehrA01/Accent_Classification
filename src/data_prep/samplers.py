import torch
from torch.utils.data import WeightedRandomSampler

def get_balanced_sampler(dataset):
    """
    Calculates weights to fix the class imbalance in the TIMIT dataset.
    Rare dialects (like NYC DR6) get high weights.
    Common dialects (like Southern DR5) get low weights.
    
    Args:
        dataset: An instance of TIMITDataset.
        
    Returns:
        WeightedRandomSampler: Plugs directly into the PyTorch DataLoader.
    """
    # 1. Count how many audio files exist for each dialect region in the current dataset
    class_counts = dataset.df['dialect_region'].value_counts().to_dict()
    
    # 2. Calculate the weight for each individual sample
    # Formula: Weight = 1.0 / Total Count of that class
    weights = [1.0 / class_counts[dataset.df.iloc[i]['dialect_region']] for i in range(len(dataset))]
    
    # 3. Convert to a PyTorch DoubleTensor (required by the sampler module)
    weights = torch.DoubleTensor(weights)
    
    # 4. Create the PyTorch Sampler
    # replacement=True allows PyTorch to sample rare audio files multiple times per epoch
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    
    return sampler