import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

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
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

warnings.filterwarnings('ignore')

from src.data_prep.quantizer import apply_quantization
from src.experiments.gmm_ubm.ubm_feature_extractor import UBMFeatureExtractor

def get_mega_gmm_data(csv_path, usage, scheme, bit_depth, save_path):
    """
    Extracts the 209-D Mega Vector SEQUENTIALLY. 
    Parallel processing with PyTorch GPU models causes memory allocation crashes.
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
    
    # Initialize the extractor (and load CREPE onto the GPU) exactly ONCE.
    extractor = UBMFeatureExtractor(sample_rate=16000)
    
    X_frames, y = [], []
    
    # Process files sequentially with a progress bar
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {usage} Audio"):
        wav_path = row['wav_path']
        label_id = label_to_id[row['dialect_region']]
        
        try:
            waveform, sr = torchaudio.load(wav_path)
            if waveform.shape[0] > 1: waveform = torch.mean(waveform, dim=0, keepdim=True)
            q_wave = apply_quantization(waveform, scheme, bit_depth)
            
            # Run extraction
            mfcc_frames = extractor.extract_gmm_features(q_wave.squeeze().numpy())
            
            if mfcc_frames is not None and len(mfcc_frames) > 0:
                X_frames.append(mfcc_frames)
                y.append(label_id)
        except Exception as e:
            # Safely skip corrupted or empty audio files
            continue
                
    X_frames, y, target_names = np.array(X_frames, dtype=object), np.array(y), np.array(dialect_labels)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X_frames=X_frames, y=y, target_names=target_names)
    return X_frames, y, target_names

def save_experiment_results(y_true, y_pred, target_names, accuracy, exp_name):
    os.makedirs("output_results/metrics", exist_ok=True)
    os.makedirs("output_results/confusion_matrices", exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f"{exp_name} - Confusion Matrix")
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
    # We no longer strictly need freeze_support since we removed multiprocessing, 
    # but it is safe to leave it.
    import multiprocessing
    multiprocessing.freeze_support() 
    
    EXP_NAME = "exp_3_1_01_gmm_ubm_16bit_MEGA_PCA"
    print(f"=== {EXP_NAME.upper()} ===")
    
    X_tr_frames, y_tr, names = get_mega_gmm_data(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/gmm_train_16b_mega.npz"
    )
    X_te_frames, y_te, _ = get_mega_gmm_data(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/gmm_test_16b_mega.npz"
    )
    
    print("\n[Step 1] Pooling training frames...")
    all_frames = np.vstack(X_tr_frames)
    sub_idx = np.random.choice(all_frames.shape[0], size=int(all_frames.shape[0]*0.50), replace=False)
    ubm_data = all_frames[sub_idx]
    
    print(f"[Step 2] Fitting PCA to un-correlate and compress from 209-D to 40-D...")
    pca = PCA(n_components=40, random_state=42)
    ubm_data_pca = pca.fit_transform(ubm_data)
    
    print("[Step 3] Training 128-Gaussian UBM on PCA features...")
    ubm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=25, random_state=42, reg_covar=1e-4)
    ubm.fit(ubm_data_pca)
    
    print("[Step 4] Adapting UBM into 8 Dialect-Specific GMMs (via Scikit-Learn Warm Start)...")
    dr_gmms = {}
    for class_id, class_name in enumerate(names):
        class_frames = np.vstack([X_tr_frames[i] for i in range(len(y_tr)) if y_tr[i] == class_id])
        class_frames_pca = pca.transform(class_frames)
        
        gmm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=5, 
                              warm_start=True, weights_init=ubm.weights_, 
                              means_init=ubm.means_, precisions_init=ubm.precisions_, reg_covar=1e-4)
        gmm.fit(class_frames_pca)
        dr_gmms[class_id] = gmm
        
    print("\n[Step 5] Scoring Test Utterances...")
    y_pred = []
    for test_idx in tqdm(range(len(X_te_frames)), desc="Scoring"):
        test_frames_pca = pca.transform(X_te_frames[test_idx])
        scores = [dr_gmms[c].score(test_frames_pca) for c in range(8)]
        y_pred.append(np.argmax(scores))
        
    acc = accuracy_score(y_te, y_pred)
    print(f"\n>>> 209-DIM FUSED GMM-UBM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    save_experiment_results(y_te, y_pred, names, acc, EXP_NAME)