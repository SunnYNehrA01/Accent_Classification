"""
Phoneme-Aligned, Gender-Dependent GMM-UBM Baseline Experiment for Accent Classification.

This script implements:
1. Vowel-aligned frame gating using TIMIT .PHN files.
2. Per-utterance Cepstral Mean & Variance Normalization (CMVN) to remove channel/speaker bias.
3. Gender-dependent UBM training (Male and Female models trained separately).
4. True Bayesian Mean-Only MAP adaptation (with relevance factor tau=16).
5. Gender-routed evaluation on the Test Set.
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

def parse_phn_vowels(phn_path):
    """
    Parses a TIMIT .PHN file to extract vowel segment boundaries (start and end sample indices).
    """
    vowels = {'aa', 'ae', 'ah', 'ao', 'ax', 'ax-h', 'axr', 'ay', 'eh', 'er', 'ey', 'ih', 'ix', 'iy', 'ow', 'oy', 'ux', 'uw'}
    intervals = []
    if not phn_path or not os.path.exists(phn_path):
        return intervals
    with open(phn_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                start, end, phn = int(parts[0]), int(parts[1]), parts[2].lower()
                if phn in vowels:
                    intervals.append((start, end))
    return intervals

def filter_vowel_frames(mfcc_frames, intervals, hop_length=160, win_length=400):
    """
    Gates MFCC frames, keeping only those whose center sample falls inside a vowel interval.
    """
    filtered = []
    for j in range(len(mfcc_frames)):
        center = j * hop_length + win_length // 2
        is_vowel = False
        for start, end in intervals:
            if start <= center < end:
                is_vowel = True
                break
        if is_vowel:
            filtered.append(mfcc_frames[j])
    if len(filtered) == 0:
        return None
    return np.array(filtered)

def apply_cmvn(frames):
    """
    Applies per-utterance Cepstral Mean & Variance Normalization.
    """
    mean = np.mean(frames, axis=0, keepdims=True)
    std = np.std(frames, axis=0, keepdims=True) + 1e-8
    return (frames - mean) / std

def extraction_worker(args):
    """
    Multiprocessing worker to load audio, quantize, extract MFCCs, filter by vowels, and apply CMVN.
    """
    wav_path, phn_path, label_id, sex, scheme, bit_depth = args
    try:
        # Load audio (natively 16-bit in TIMIT)
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Apply quantization
        q_wave = apply_quantization(waveform, scheme, bit_depth)
        
        # Extract 120-D MFCCs
        extractor = CPUFeatureExtractor(sample_rate=sr)
        features = extractor.extract_features(q_wave.squeeze().numpy())
        mfcc_frames = features['mfcc_120_frames'].T  # Shape: (Frames, 120)
        
        # Filter vowel frames
        intervals = parse_phn_vowels(phn_path)
        vowel_frames = filter_vowel_frames(mfcc_frames, intervals)
        
        if vowel_frames is None:
            return None
            
        # Apply CMVN
        normalized_frames = apply_cmvn(vowel_frames)
        return normalized_frames, label_id, sex
    except Exception as e:
        print(f"Error processing {wav_path}: {e}")
        return None

def get_vowel_aligned_data(csv_path, usage, scheme, bit_depth, save_path, num_cores=4):
    """
    Loads/Extracts phoneme-aligned normalized MFCC data and caches it to disk.
    """
    if os.path.exists(save_path):
        print(f"-> Loading Cached Vowel-Aligned Data: {save_path}")
        data = np.load(save_path, allow_pickle=True)
        return data['X_list'], data['y_list'], data['sex_list'], data['target_names']
        
    print(f"-> Extracting {usage.upper()} Vowel-Aligned Features (Scheme {scheme}, {bit_depth}-bit)...")
    df = pd.read_csv(csv_path)
    # Exclude identical 'SA' sentence types to prevent leakage
    df = df[(df['usage'] == usage) & (df['sentence_type'] != 'sa')].reset_index(drop=True)
    
    dialect_labels = sorted(df['dialect_region'].unique())
    label_to_id = {dr: i for i, dr in enumerate(dialect_labels)}
    
    tasks = [(row['wav_path'], row['phn_path'], label_to_id[row['dialect_region']], row['sex'], scheme, bit_depth) 
             for _, row in df.iterrows()]
    
    X_list, y_list, sex_list = [], [], []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [executor.submit(extraction_worker, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(tasks), desc="Processing"):
            res = future.result()
            if res is not None:
                frames, label, sex = res
                X_list.append(frames)
                y_list.append(label)
                sex_list.append(sex)
                
    X_list, y_list, sex_list = np.array(X_list, dtype=object), np.array(y_list), np.array(sex_list)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X_list=X_list, y_list=y_list, sex_list=sex_list, target_names=np.array(dialect_labels))
    return X_list, y_list, sex_list, dialect_labels

def adapt_ubm_means(ubm, X_class, tau=16.0):
    """
    Performs Mean-Only MAP adaptation of the UBM parameters for a given class.
    """
    T, D = X_class.shape
    M = ubm.n_components
    
    # 1. Compute posterior probabilities (responsibilities)
    gammas = ubm.predict_proba(X_class)  # Shape: (T, M)
    
    # 2. Compute component-wise data counts
    N_m = np.sum(gammas, axis=0)  # Shape: (M,)
    
    # 3. Compute class-specific means for each component
    # (gammas.T @ X_class) yields shape (M, D)
    x_bar = (gammas.T @ X_class) / (N_m.reshape(-1, 1) + 1e-8)
    
    # 4. Compute adaptation coefficients
    alpha = N_m / (N_m + tau)
    
    # 5. Adapt the means
    adapted_means = alpha.reshape(-1, 1) * x_bar + (1.0 - alpha).reshape(-1, 1) * ubm.means_
    return adapted_means

def build_dialect_gmms(ubm, X_list, y_list, num_classes, tau=16.0):
    """
    Adapts the UBM model for each dialect class using Mean-Only MAP adaptation.
    """
    dialect_gmms = {}
    for class_id in range(num_classes):
        class_frames_list = [X_list[i] for i in range(len(y_list)) if y_list[i] == class_id]
        if len(class_frames_list) == 0:
            # Fallback to UBM if no class frames are available
            dialect_gmms[class_id] = ubm
            continue
            
        class_frames = np.vstack(class_frames_list)
        adapted_means = adapt_ubm_means(ubm, class_frames, tau=tau)
        
        # Instantiate GMM and copy UBM parameters
        gmm = GaussianMixture(n_components=ubm.n_components, covariance_type='diag')
        gmm.weights_ = ubm.weights_
        gmm.means_ = adapted_means
        gmm.covariances_ = ubm.covariances_
        gmm.precisions_cholesky_ = ubm.precisions_cholesky_
        dialect_gmms[class_id] = gmm
        
    return dialect_gmms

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
    
    EXP_NAME = "exp_3_1_01_gmm_ubm_16bit_phoneme_aligned"
    print(f"=== {EXP_NAME.upper()} ===")
    
    # 1. Load Vowel-Aligned Data (Scheme 6, 16-bit)
    X_tr, y_tr, sex_tr, names = get_vowel_aligned_data(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/gmm_vowel_train_16b.npz", num_cores=4
    )
    X_te, y_te, sex_te, _ = get_vowel_aligned_data(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/gmm_vowel_test_16b.npz", num_cores=4
    )
    
    # 2. Split train data by gender
    male_train_idx = (sex_tr == 'm')
    female_train_idx = (sex_tr == 'f')
    
    X_tr_male = X_tr[male_train_idx]
    y_tr_male = y_tr[male_train_idx]
    
    X_tr_female = X_tr[female_train_idx]
    y_tr_female = y_tr[female_train_idx]
    
    # 3. Train Gender-Dependent UBMs (128 Gaussian components, diagonal covariance)
    # Male UBM
    print("\n[Step 1A] Training Male UBM (128 Gaussians) on Male Vowel Frames...")
    male_all_frames = np.vstack(X_tr_male)
    male_sub_idx = np.random.choice(male_all_frames.shape[0], size=min(100000, int(male_all_frames.shape[0]*0.5)), replace=False)
    male_ubm_data = male_all_frames[male_sub_idx]
    
    ubm_male = GaussianMixture(n_components=128, covariance_type='diag', max_iter=25, random_state=42)
    ubm_male.fit(male_ubm_data)
    
    # Female UBM
    print("\n[Step 1B] Training Female UBM (128 Gaussians) on Female Vowel Frames...")
    female_all_frames = np.vstack(X_tr_female)
    female_sub_idx = np.random.choice(female_all_frames.shape[0], size=min(100000, int(female_all_frames.shape[0]*0.5)), replace=False)
    female_ubm_data = female_all_frames[female_sub_idx]
    
    ubm_female = GaussianMixture(n_components=128, covariance_type='diag', max_iter=25, random_state=42)
    ubm_female.fit(female_ubm_data)
    
    # 4. Perform MAP Adaptation for Male and Female Models
    print("\n[Step 2A] Adapting Male UBM into 8 Male Dialect GMMs (tau=16)...")
    male_dialect_gmms = build_dialect_gmms(ubm_male, X_tr_male, y_tr_male, num_classes=8, tau=16.0)
    
    print("[Step 2B] Adapting Female UBM into 8 Female Dialect GMMs (tau=16)...")
    female_dialect_gmms = build_dialect_gmms(ubm_female, X_tr_female, y_tr_female, num_classes=8, tau=16.0)
    
    # 5. Evaluate Test Set (routed by speaker gender)
    print("\n[Step 3] Scoring Test Utterances routed by speaker gender...")
    y_pred = []
    for test_idx in tqdm(range(len(X_te)), desc="Scoring"):
        gender = sex_te[test_idx]
        test_frames = X_te[test_idx]
        
        if gender == 'm':
            scores = [male_dialect_gmms[c].score(test_frames) for c in range(8)]
        else:
            scores = [female_dialect_gmms[c].score(test_frames) for c in range(8)]
            
        y_pred.append(np.argmax(scores))
        
    y_pred = np.array(y_pred)
    acc = accuracy_score(y_te, y_pred)
    print(f"\n>>> 16-BIT PHONEME-ALIGNED GMM-UBM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    # Save results and confusion matrix
    save_experiment_results(y_te, y_pred, names, acc, EXP_NAME)
