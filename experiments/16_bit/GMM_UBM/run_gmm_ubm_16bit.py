"""
16-Bit GMM-UBM Baseline Experiment for Accent Classification.

This script trains a Universal Background Model (UBM) on 16-bit clean TIMIT speech
and adapts it to 8 dialect-specific GMMs using MAP adaptation. The classifier
evaluates test utterances by computing log-likelihood scores for each dialect.
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import torchaudio
import torch
import warnings
import concurrent.futures
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

warnings.filterwarnings('ignore')

from src.data_prep.quantizer import apply_quantization
from src.data_prep.feature_extractor_cpu import CPUFeatureExtractor

def gmm_extraction_worker(args):
    """
    Worker function to extract 2D MFCC frames from a single audio file.
    
    Args:
        args (tuple): (wav_path, label_id, scheme, bit_depth)
        
    Returns:
        tuple: (mfcc_frames, label_id) where mfcc_frames has shape (Frames, 120)
    """
    wav_path, label_id, scheme, bit_depth = args
    try:
        # Load audio (natively 16-bit in TIMIT)
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Apply the specified quantization scheme
        q_wave = apply_quantization(waveform, scheme, bit_depth)
        
        # Extract handcrafted features using CPU extractor
        extractor = CPUFeatureExtractor(sample_rate=sr)
        features = extractor.extract_features(q_wave.squeeze().numpy())
        
        # Transpose MFCCs from (120, Frames) to (Frames, 120) for GMM input
        mfcc_frames = features['mfcc_120_frames'].T 
        return mfcc_frames, label_id
    except Exception as e:
        print(f"Error processing {wav_path}: {e}")
        return None, None

def get_gmm_data(csv_path, usage, scheme, bit_depth, save_path, num_cores=4):
    """
    Extracts frame-level features in parallel and caches them to disk.
    
    Args:
        csv_path (str): Path to timit_utterances.csv metadata file.
        usage (str): 'train' or 'test'.
        scheme (int): Quantization scheme index.
        bit_depth (int): Target bit depth.
        save_path (str): Cache output path (.npz).
        num_cores (int): Number of CPU cores to use.
        
    Returns:
        tuple: (X_frames, y, target_names)
    """
    if os.path.exists(save_path):
        print(f"-> Loading Cached GMM Data: {save_path}")
        data = np.load(save_path, allow_pickle=True)
        return data['X_frames'], data['y'], data['target_names']
        
    print(f"-> Extracting {usage.upper()} Frame-Level Features (Scheme {scheme}, {bit_depth}-bit)...")
    df = pd.read_csv(csv_path)
    # Exclude identical 'SA' sentence types to prevent leakage
    df = df[(df['usage'] == usage) & (df['sentence_type'] != 'sa')].reset_index(drop=True)
    
    dialect_labels = sorted(df['dialect_region'].unique())
    label_to_id = {dr: i for i, dr in enumerate(dialect_labels)}
    
    tasks = [(row['wav_path'], label_to_id[row['dialect_region']], scheme, bit_depth) for _, row in df.iterrows()]
    X_frames, y = [], []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [executor.submit(gmm_extraction_worker, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(tasks), desc="Extracting"):
            feat, label = future.result()
            if feat is not None:
                X_frames.append(feat)
                y.append(label)
                
    X_frames, y, target_names = np.array(X_frames, dtype=object), np.array(y), np.array(dialect_labels)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X_frames=X_frames, y=y, target_names=target_names)
    return X_frames, y, target_names

def save_experiment_results(y_true, y_pred, target_names, accuracy, exp_name):
    """
    Saves performance reports and outputs a percentage-normalized confusion matrix.
    """
    os.makedirs("output_results/metrics", exist_ok=True)
    os.makedirs("output_results/confusion_matrices", exist_ok=True)
    
    # 1. Generate and save Normalized Confusion Matrix (percentages)
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm * 100, annot=True, fmt='.1f', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f"{exp_name} - Confusion Matrix (%)")
    plt.ylabel('True Accent')
    plt.xlabel('Predicted Accent')
    plt.tight_layout()
    plt.savefig(f"output_results/confusion_matrices/{exp_name}.png")
    plt.close()

    # 2. Save Classification Report as JSON
    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    results = {
        "experiment": exp_name,
        "overall_accuracy": accuracy,
        "macro_f1": report['macro avg']['f1-score'],
        "classification_report": report
    }
    with open(f"output_results/metrics/{exp_name}.json", "w") as f:
        json.dump(results, f, indent=4)
    print(f"-> Results saved to output_results/metrics/{exp_name}.json")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support() 
    
    EXP_NAME = "exp_3_1_01_gmm_ubm_16bit"
    print(f"=== {EXP_NAME.upper()} ===")
    
    # Extract/Load 16-bit baseline data (Scheme 6, 16-bit)
    X_tr_frames, y_tr, names = get_gmm_data(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/gmm_train_16b.npz", num_cores=4
    )
    X_te_frames, y_te, _ = get_gmm_data(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/gmm_test_16b.npz", num_cores=4
    )
    
    # 1. Train Universal Background Model (UBM)
    print("\n[Step 1] Training 128-Gaussian UBM (Subsampling 20% of frames)...")
    all_frames = np.vstack(X_tr_frames)
    sub_idx = np.random.choice(all_frames.shape[0], size=int(all_frames.shape[0]*0.2), replace=False)
    ubm_data = all_frames[sub_idx]
    
    ubm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=20, random_state=42)
    ubm.fit(ubm_data)
    
    # 2. Train Dialect-Specific GMMs (MAP Adaptation)
    print("[Step 2] Adapting UBM into 8 Dialect-Specific GMMs...")
    dr_gmms = {}
    for class_id, class_name in enumerate(names):
        class_frames = np.vstack([X_tr_frames[i] for i in range(len(y_tr)) if y_tr[i] == class_id])
        gmm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=10, 
                              warm_start=True, weights_init=ubm.weights_, 
                              means_init=ubm.means_, precisions_init=ubm.precisions_)
        gmm.fit(class_frames)
        dr_gmms[class_id] = gmm
        
    # 3. Evaluate Test Set
    print("\n[Step 3] Scoring Test Utterances via Log-Likelihood...")
    y_pred = []
    for test_idx in tqdm(range(len(X_te_frames)), desc="Scoring"):
        scores = [dr_gmms[c].score(X_te_frames[test_idx]) for c in range(8)]
        y_pred.append(np.argmax(scores))
        
    acc = accuracy_score(y_te, y_pred)
    print(f"\n>>> 16-BIT GMM-UBM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    # Save results
    save_experiment_results(y_te, y_pred, names, acc, EXP_NAME)
