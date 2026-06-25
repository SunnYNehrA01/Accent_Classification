"""
16-Bit SVM Baseline Experiment for Accent Classification.

This script extracts the 129-dimensional handcrafted feature vector for each utterance
and trains a Support Vector Machine (SVM) classifier with an RBF kernel to classify
the 8 regional dialects.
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
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

warnings.filterwarnings('ignore')

from src.data_prep.quantizer import apply_quantization
from src.data_prep.feature_extractor_cpu import CPUFeatureExtractor

def svm_extraction_worker(args):
    """
    Worker function to extract the 129-D utterance feature vector from a single audio file.
    
    Args:
        args (tuple): (wav_path, label_id, scheme, bit_depth)
        
    Returns:
        tuple: (utterance_vector, label_id)
    """
    wav_path, label_id, scheme, bit_depth = args
    try:
        # Load audio (natively 16-bit in TIMIT)
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Apply the specified quantization scheme
        q_wave = apply_quantization(waveform, scheme, bit_depth)
        
        # Extract features using CPU feature extractor
        extractor = CPUFeatureExtractor(sample_rate=sr)
        features = extractor.extract_features(q_wave.squeeze().numpy())
        
        # Pull 129-D aggregated utterance feature vector
        utterance_vector = features['svm_utterance_vector']
        return utterance_vector, label_id
    except Exception as e:
        print(f"Error processing {wav_path}: {e}")
        return None, None

def get_svm_data(csv_path, usage, scheme, bit_depth, save_path, num_cores=4):
    """
    Extracts utterance-level features in parallel and caches them to disk.
    """
    if os.path.exists(save_path):
        print(f"-> Loading Cached SVM Data: {save_path}")
        data = np.load(save_path, allow_pickle=True)
        return data['X'], data['y'], data['target_names']
        
    print(f"-> Extracting {usage.upper()} Utterance-Level Features (Scheme {scheme}, {bit_depth}-bit)...")
    df = pd.read_csv(csv_path)
    # Exclude identical 'SA' sentence types to prevent leakage
    df = df[(df['usage'] == usage) & (df['sentence_type'] != 'sa')].reset_index(drop=True)
    
    dialect_labels = sorted(df['dialect_region'].unique())
    label_to_id = {dr: i for i, dr in enumerate(dialect_labels)}
    
    tasks = [(row['wav_path'], label_to_id[row['dialect_region']], scheme, bit_depth) for _, row in df.iterrows()]
    X, y = [], []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [executor.submit(svm_extraction_worker, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(tasks), desc="Extracting"):
            feat, label = future.result()
            if feat is not None:
                X.append(feat)
                y.append(label)
                
    X, y, target_names = np.array(X), np.array(y), np.array(dialect_labels)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X=X, y=y, target_names=target_names)
    return X, y, target_names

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
    
    EXP_NAME = "exp_3_1_svm_16bit"
    print(f"=== {EXP_NAME.upper()} ===")
    
    # Extract/Load 16-bit baseline data (Scheme 6, 16-bit)
    X_tr, y_tr, names = get_svm_data(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/svm_train_16b.npz", num_cores=4
    )
    X_te, y_te, _ = get_svm_data(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/svm_test_16b.npz", num_cores=4
    )
    
    # 1. Fit Standard Scaler
    print("\n[Step 1] Normalizing 129-D features (StandardScaler)...")
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)
    
    # 2. Train SVM Classifier
    print("[Step 2] Training Support Vector Classifier (RBF kernel, balanced class weights)...")
    # C=1.0 and gamma='scale' are standard baselines
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42)
    svm.fit(X_tr_scaled, y_tr)
    
    # 3. Evaluate Test Set
    print("[Step 3] Predicting dialects on Test Set...")
    y_pred = svm.predict(X_te_scaled)
        
    acc = accuracy_score(y_te, y_pred)
    print(f"\n>>> 16-BIT SVM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    # Save results
    save_experiment_results(y_te, y_pred, names, acc, EXP_NAME)
