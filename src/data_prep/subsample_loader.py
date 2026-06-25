import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def get_subsampled_metadata(csv_path, usage='train', size=1000, filter_sa=True, random_state=42):
    """
    Loads the TIMIT metadata CSV and performs a stratified sample of the specified size
    based on the dialect region (dialect_region) to keep a balanced class representation.
    
    Args:
        csv_path (str): Path to timit_utterances.csv
        usage (str): 'train' or 'test'
        size (int): The target number of samples to return.
        filter_sa (bool): If True, filters out SA sentence types.
        random_state (int): The seed for reproducibility.
        
    Returns:
        pd.DataFrame: The subsampled, class-stratified DataFrame.
    """
    df = pd.read_csv(csv_path)
    
    # 1. Filter by train/test usage
    df = df[df['usage'] == usage].reset_index(drop=True)
    
    # 2. Filter out 'sa' sentences if requested
    if filter_sa:
        df = df[df['sentence_type'] != 'sa'].reset_index(drop=True)
        
    total_samples = len(df)
    if size >= total_samples:
        print(f"Requested subsample size {size} is greater than or equal to available samples ({total_samples}). Returning full set.")
        return df
        
    # 3. Stratified sampling
    # We want to extract 'size' samples while keeping the proportions of 'dialect_region' equal
    # We use train_test_split from sklearn to do this stratification easily.
    test_frac = size / total_samples
    
    _, subsample_df = train_test_split(
        df,
        test_size=test_frac,
        stratify=df['dialect_region'],
        random_state=random_state
    )
    
    subsample_df = subsample_df.reset_index(drop=True)
    print(f"Subsampled {len(subsample_df)} utterances from {total_samples} available samples (Usage: {usage}, Stratified by dialect).")
    return subsample_df

if __name__ == '__main__':
    # Simple test of the script
    import os
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    csv_file = os.path.join(project_root, 'data', 'timit_utterances.csv')
    if os.path.exists(csv_file):
        df_sub = get_subsampled_metadata(csv_file, usage='train', size=300)
        print("Subsample dialect distribution:")
        print(df_sub['dialect_region'].value_counts())
    else:
        print(f"TIMIT CSV not found at {csv_file}")
