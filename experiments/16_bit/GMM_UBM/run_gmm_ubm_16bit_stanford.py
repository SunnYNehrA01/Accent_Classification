"""
16-Bit Stanford replication GMM experiment for Accent Classification.

This script implements the Stanford replication baseline:
1. Extracts 39-D features (13 MFCCs + Deltas + Double Deltas).
2. Trains 8 independent dialect-specific GMMs (35 components each, no UBM).
3. Evaluates test utterances and saves a percentage-normalized confusion matrix.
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
from src.experiments.stanford_gmm.stanford_feature_extractor import StanfordFeatureExtractor

def stanford_extraction_worker(args):
    """Parallel extraction worker for Stanford features."""
    wav_path, label_id, scheme, bit_depth = args
    try:
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        q_wave = apply_quantization(waveform, scheme, bit_depth)
        
        extractor = StanfordFeatureExtractor(sample_rate=sr)
        mfcc_frames = extractor.extract_features(q_wave.squeeze().numpy())
        return mfcc_frames, label_id
    except Exception:
        return None, None

def get_stanford_data(csv_path, usage, scheme, bit_depth, save_path, num_cores=4):
    """Retrieves or extracts the 39-D Stanford features."""
    if os.path.exists(save_path):
        print(f"-> Loading Cached 39-D Data: {save_path}")
        data = np.load(save_path, allow_pickle=True)
        return data['X_frames'], data['y'], data['target_names']
        
    print(f"-> Extracting {usage.upper()} 39-D Features (Scheme {scheme}, {bit_depth}-bit)...")
    df = pd.read_csv(csv_path)
    df = df[(df['usage'] == usage) & (df['sentence_type'] != 'sa')].reset_index(drop=True)
    
    dialect_labels = sorted(df['dialect_region'].unique())
    label_to_id = {dr: i for i, dr in enumerate(dialect_labels)}
    
    tasks = [(row['wav_path'], label_to_id[row['dialect_region']], scheme, bit_depth) for _, row in df.iterrows()]
    X_frames, y = [], []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [executor.submit(stanford_extraction_worker, task) for task in tasks]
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
    """Saves metrics and a percentage-normalized confusion matrix."""
    os.makedirs("output_results/metrics", exist_ok=True)
    os.makedirs("output_results/confusion_matrices", exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm * 100, annot=True, fmt='.1f', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f"{exp_name} - Confusion Matrix (%)")
    plt.ylabel('True Accent')
    plt.xlabel('Predicted Accent')
    plt.tight_layout()
    plt.savefig(f"output_results/confusion_matrices/{exp_name}.png")
    plt.close()

    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    results = {
        "experiment": exp_name,
        "overall_accuracy": accuracy,
        "macro_f1": report['macro avg']['f1-score'],
        "classification_report": report
    }
    with open(f"output_results/metrics/{exp_name}.json", "w") as f:
        json.dump(results, f, indent=4)
    print(f"-> Saved to output_results/metrics/{exp_name}.json")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support() 
    
    EXP_NAME = "exp_3_1_01b_stanford_gmm_16bit"
    print(f"=== {EXP_NAME.upper()} ===")
    
    X_tr_frames, y_tr, names = get_stanford_data(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/stanford_train_16b.npz", num_cores=4
    )
    X_te_frames, y_te, _ = get_stanford_data(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/stanford_test_16b.npz", num_cores=4
    )
    
    print("\n[Step 1] Training 8 Independent GMMs (35 Gaussians each)...")
    dr_gmms = {}
    for class_id, class_name in enumerate(names):
        print(f"         Training GMM for {class_name}...")
        class_frames = np.vstack([X_tr_frames[i] for i in range(len(y_tr)) if y_tr[i] == class_id])
        
        gmm = GaussianMixture(n_components=35, covariance_type='diag', max_iter=100, 
                              random_state=42, reg_covar=1e-4)
        gmm.fit(class_frames)
        dr_gmms[class_id] = gmm
        
    print("\n[Step 2] Scoring Test Utterances...")
    y_pred = []
    for test_idx in tqdm(range(len(X_te_frames)), desc="Scoring"):
        scores = [dr_gmms[c].score(X_te_frames[test_idx]) for c in range(8)]
        y_pred.append(np.argmax(scores))
        
    acc = accuracy_score(y_te, y_pred)
    print(f"\n>>> STANFORD REPLICATION ACCURACY: {acc * 100:.2f}% <<<\n")
    
    save_experiment_results(y_te, y_pred, names, acc, EXP_NAME)
