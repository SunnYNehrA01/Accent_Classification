"""
16-Bit i-vector + LDA + SVM Baseline Experiment for Accent Classification.

This script implements an utterance-level compression and classification pipeline:
1. Extract 209-D frame-level Mega-Vectors.
2. Apply PCA to reduce frame-level features from 209-D to 40-D.
3. Train a 128-Gaussian UBM.
4. Extract 5120-D Supervectors (adapted GMM means).
5. Project Supervectors to 400-D i-vectors (Total Variability space).
6. Apply LDA to compress i-vectors into 7-D Accent space.
7. Train and evaluate an SVM classifier with an RBF kernel.
"""

import sys
import os
import json
import numpy as np
import pandas as pd
import torchaudio
import torch
import warnings
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

warnings.filterwarnings('ignore')

from src.data_prep.quantizer import apply_quantization
from src.experiments.gmm_ubm.ubm_feature_extractor import UBMFeatureExtractor

def get_mega_data_sequential(csv_path, usage, scheme, bit_depth, save_path):
    """
    Loads or extracts the 209-D Mega-Vectors sequentially to prevent memory crashes.
    """
    if os.path.exists(save_path):
        print(f"-> Loading Cached 209-D Mega-Vector Data: {save_path}")
        data = np.load(save_path, allow_pickle=True)
        return data['X_frames'], data['y'], data['target_names']
        
    print(f"-> Extracting {usage.upper()} 209-D Mega-Vectors (Scheme {scheme}, {bit_depth}-bit)...")
    df = pd.read_csv(csv_path)
    df = df[(df['usage'] == usage) & (df['sentence_type'] != 'sa')].reset_index(drop=True)
    
    dialect_labels = sorted(df['dialect_region'].unique())
    label_to_id = {dr: i for i, dr in enumerate(dialect_labels)}
    
    # Initialize the UBM Feature Extractor (VAD + CMVN + GPU CREPE pitch tracker)
    extractor = UBMFeatureExtractor(sample_rate=16000)
    X_frames, y = [], []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {usage} Audio"):
        try:
            waveform, sr = torchaudio.load(row['wav_path'])
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            q_wave = apply_quantization(waveform, scheme, bit_depth)
            
            mfcc_frames = extractor.extract_gmm_features(q_wave.squeeze().numpy())
            if mfcc_frames is not None and len(mfcc_frames) > 0:
                X_frames.append(mfcc_frames)
                y.append(label_to_id[row['dialect_region']])
        except Exception as e:
            print(f"Error processing {row['wav_path']}: {e}")
            continue
                
    X_frames, y, target_names = np.array(X_frames, dtype=object), np.array(y), np.array(dialect_labels)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X_frames=X_frames, y=y, target_names=target_names)
    return X_frames, y, target_names

def extract_supervector(ubm, frames):
    """
    Extracts the 1st-order Baum-Welch statistics (Means) for an utterance.
    Flattens the 128x40 matrix into a 5120-Dimensional Supervector.
    
    Args:
        ubm: Trained GaussianMixture model.
        frames (np.ndarray): Frame-level features of shape (Frames, Features).
        
    Returns:
        np.ndarray: Flattened 5120-D supervector.
    """
    # Get probability of each frame belonging to each Gaussian component
    posteriors = ubm.predict_proba(frames) # Shape: (Frames, 128)
    
    # Calculate soft counts to prevent division by zero
    n_k = posteriors.sum(axis=0) + 1e-10
    
    # Calculate the adapted means for this specific utterance
    adapted_means = np.dot(posteriors.T, frames) / n_k[:, np.newaxis] # Shape: (128, 40)
    
    # Flatten into a single 1D vector (5120 dimensions)
    return adapted_means.flatten()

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
    print(f"-> Saved metrics to output_results/metrics/{exp_name}.json")

if __name__ == "__main__":
    EXP_NAME = "exp_3_1_02_ivector_svm_16bit"
    print(f"=== {EXP_NAME.upper()} ===")
    
    # 1. Load the 209-D Mega Vectors (Scheme 6, 16-bit)
    X_tr_frames, y_train, names = get_mega_data_sequential(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/gmm_train_16b_mega.npz"
    )
    X_te_frames, y_test, _ = get_mega_data_sequential(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/gmm_test_16b_mega.npz"
    )
    
    # 2. Frame-Level PCA (209-D -> 40-D)
    # PCA is used to decorrelate the fused acoustic features and satisfy diagonal covariance.
    print("\n[Step 1] Fitting Frame-Level PCA (209-D to 40-D)...")
    all_tr_frames = np.vstack(X_tr_frames)
    frame_pca = PCA(n_components=40, random_state=42)
    frame_pca.fit(all_tr_frames)
    
    # 3. Train the UBM
    print("[Step 2] Training 128-Gaussian UBM...")
    # Subsample 50% for UBM training speed
    sub_idx = np.random.choice(all_tr_frames.shape[0], size=int(all_tr_frames.shape[0]*0.50), replace=False)
    ubm_data_pca = frame_pca.transform(all_tr_frames[sub_idx])
    
    ubm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=25, random_state=42, reg_covar=1e-4)
    ubm.fit(ubm_data_pca)
    
    # 4. Extract Supervectors (The 5120-D Fingerprints)
    print("[Step 3] Extracting 5120-D Supervectors for all utterances...")
    X_train_sv = []
    for frames in tqdm(X_tr_frames, desc="Train Supervectors"):
        X_train_sv.append(extract_supervector(ubm, frame_pca.transform(frames)))
        
    X_test_sv = []
    for frames in tqdm(X_te_frames, desc="Test Supervectors"):
        X_test_sv.append(extract_supervector(ubm, frame_pca.transform(frames)))
        
    X_train_sv = np.array(X_train_sv)
    X_test_sv = np.array(X_test_sv)
    
    # 5. The "i-vector" Projection (Total Variability Space)
    print("\n[Step 4] Projecting Supervectors to 400-D i-vectors (PCA)...")
    # PCA acts as a Total Variability matrix here to compress high-dimensional supervectors
    n_components_ivector = min(400, X_train_sv.shape[0])
    tv_pca = PCA(n_components=n_components_ivector, random_state=42)
    
    X_train_ivec = tv_pca.fit_transform(X_train_sv)
    X_test_ivec = tv_pca.transform(X_test_sv)
    
    # 6. Channel Compensation (Linear Discriminant Analysis)
    print("[Step 5] Applying LDA to compress 400-D i-vectors into 7-D Accent Space...")
    # LDA finds axes that maximize class separation and minimize channel/session variability.
    lda = LinearDiscriminantAnalysis(n_components=7)
    X_train_lda = lda.fit_transform(X_train_ivec, y_train)
    X_test_lda = lda.transform(X_test_ivec)
    
    # 7. Classification (SVM + Cosine/RBF similarity)
    print("[Step 6] Training final Support Vector Machine...")
    scaler = StandardScaler()
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced')
    svm.fit(scaler.fit_transform(X_train_lda), y_train)
    
    print("\n[Step 7] Scoring Test Utterances...")
    y_pred = svm.predict(scaler.transform(X_test_lda))
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n>>> I-VECTOR + LDA + SVM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    save_experiment_results(y_test, y_pred, names, acc, EXP_NAME)
