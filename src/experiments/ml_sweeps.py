"""
Shared library for systematic quantization sweeps (2, 4, 8-bit; schemes 2, 3, 4, 5).
Optimized with parallel feature extraction, feature caching, and standard logging.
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
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from src.data_prep.quantizer import apply_quantization
from src.data_prep.feature_extractor_cpu import CPUFeatureExtractor
from src.experiments.gmm_ubm.ubm_feature_extractor import UBMFeatureExtractor

warnings.filterwarnings('ignore')

# Mapping bit depth to experiment index
BD_TO_IDX = {
    16: 1,
    1: 2,
    2: 3,
    4: 4,
    8: 5
}

def get_exp_name(model_type, bit_depth, scheme):
    bd_idx = BD_TO_IDX.get(bit_depth, 0)
    if model_type == "gmm_ubm":
        return f"exp_3_{bd_idx}_01_gmm_ubm_{bit_depth}bit_scheme{scheme}"
    elif model_type == "svm":
        return f"exp_3_{bd_idx}_svm_{bit_depth}bit_scheme{scheme}"
    elif model_type == "ivector":
        return f"exp_3_{bd_idx}_02_ivector_svm_{bit_depth}bit_scheme{scheme}"
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# ==========================================================
# 1. Feature Extraction & Caching for GMM-UBM and SVM
# ==========================================================

def gmm_svm_worker(args):
    wav_path, label_id, scheme, bit_depth = args
    try:
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        q_wave = apply_quantization(waveform, scheme, bit_depth)
        
        extractor = CPUFeatureExtractor(sample_rate=sr)
        features = extractor.extract_features(q_wave.squeeze().numpy())
        
        # mfcc_120_frames is transposed to (Frames, 120)
        mfcc_frames = features['mfcc_120_frames'].T 
        svm_vector = features['svm_utterance_vector']
        return mfcc_frames, svm_vector, label_id
    except Exception as e:
        print(f"Error extracting features for {wav_path}: {e}")
        return None

def get_gmm_svm_features(csv_path, usage, scheme, bit_depth, num_cores=4):
    save_path = f"data/results/gmm_svm_{usage}_{bit_depth}b_sch{scheme}.npz"
    if os.path.exists(save_path):
        print(f"-> Loading Cached GMM/SVM Features: {save_path}")
        data = np.load(save_path, allow_pickle=True)
        return data['X_gmm_frames'], data['X_svm'], data['y'], data['target_names']
        
    print(f"-> Extracting {usage.upper()} GMM/SVM Features (Scheme {scheme}, {bit_depth}-bit)...")
    df = pd.read_csv(csv_path)
    df = df[(df['usage'] == usage) & (df['sentence_type'] != 'sa')].reset_index(drop=True)
    
    dialect_labels = sorted(df['dialect_region'].unique())
    label_to_id = {dr: i for i, dr in enumerate(dialect_labels)}
    
    tasks = [(row['wav_path'], label_to_id[row['dialect_region']], scheme, bit_depth) for _, row in df.iterrows()]
    X_gmm_frames, X_svm, y = [], [], []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
        futures = [executor.submit(gmm_svm_worker, task) for task in tasks]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(tasks), desc="Extracting"):
            res = future.result()
            if res is not None:
                mfcc, svm_vec, label = res
                X_gmm_frames.append(mfcc)
                X_svm.append(svm_vec)
                y.append(label)
                
    X_gmm_frames = np.array(X_gmm_frames, dtype=object)
    X_svm = np.array(X_svm)
    y = np.array(y)
    target_names = np.array(dialect_labels)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X_gmm_frames=X_gmm_frames, X_svm=X_svm, y=y, target_names=target_names)
    return X_gmm_frames, X_svm, y, target_names

# ==========================================================
# 2. Feature Extraction & Caching for i-vector
# ==========================================================

def ivector_worker(args):
    wav_path, label_id, scheme, bit_depth = args
    try:
        waveform, sr = torchaudio.load(wav_path)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        q_wave = apply_quantization(waveform, scheme, bit_depth)
        
        extractor = UBMFeatureExtractor(sample_rate=16000)
        mfcc_frames = extractor.extract_gmm_features(q_wave.squeeze().numpy())
        return mfcc_frames, label_id
    except Exception as e:
        print(f"Error extracting i-vector features for {wav_path}: {e}")
        return None

def get_ivector_features(csv_path, usage, scheme, bit_depth, num_cores=4):
    save_path = f"data/results/ivector_{usage}_{bit_depth}b_sch{scheme}.npz"
    if os.path.exists(save_path):
        print(f"-> Loading Cached i-vector Features: {save_path}")
        data = np.load(save_path, allow_pickle=True)
        return data['X_frames'], data['y'], data['target_names']
        
    print(f"-> Extracting {usage.upper()} i-vector Features (Scheme {scheme}, {bit_depth}-bit)...")
    df = pd.read_csv(csv_path)
    df = df[(df['usage'] == usage) & (df['sentence_type'] != 'sa')].reset_index(drop=True)
    
    dialect_labels = sorted(df['dialect_region'].unique())
    label_to_id = {dr: i for i, dr in enumerate(dialect_labels)}
    
    tasks = [(row['wav_path'], label_to_id[row['dialect_region']], scheme, bit_depth) for _, row in df.iterrows()]
    X_frames, y = [], []
    
    # Run sequentially or with processes to avoid GPU CUDA CREPE context crashes if running on GPU
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        for task in tqdm(tasks, desc="Extracting (Seq-GPU)"):
            res = ivector_worker(task)
            if res is not None:
                mfcc, label = res
                X_frames.append(mfcc)
                y.append(label)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=num_cores) as executor:
            futures = [executor.submit(ivector_worker, task) for task in tasks]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(tasks), desc="Extracting (Parallel)"):
                res = future.result()
                if res is not None:
                    mfcc, label = res
                    X_frames.append(mfcc)
                    y.append(label)
                    
    X_frames = np.array(X_frames, dtype=object)
    y = np.array(y)
    target_names = np.array(dialect_labels)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, X_frames=X_frames, y=y, target_names=target_names)
    return X_frames, y, target_names

# ==========================================================
# 3. Model Runners and Result Savers
# ==========================================================

def save_experiment_results(y_true, y_pred, target_names, accuracy, exp_name):
    os.makedirs("output_results/metrics", exist_ok=True)
    os.makedirs("output_results/confusion_matrices", exist_ok=True)
    
    # 1. Save normalized confusion matrix
    cm = confusion_matrix(y_true, y_pred, normalize='true')
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm * 100, annot=True, fmt='.1f', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f"{exp_name} - Confusion Matrix (%)")
    plt.ylabel('True Accent')
    plt.xlabel('Predicted Accent')
    plt.tight_layout()
    plt.savefig(f"output_results/confusion_matrices/{exp_name}.png")
    plt.close()

    # 2. Save classification report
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

def run_gmm_ubm(bit_depth, scheme, csv_path="data/timit_utterances.csv", num_cores=4):
    exp_name = get_exp_name("gmm_ubm", bit_depth, scheme)
    print(f"\n=== Running {exp_name.upper()} ===")
    
    # Load features
    X_tr, _, y_tr, names = get_gmm_svm_features(csv_path, 'train', scheme, bit_depth, num_cores=num_cores)
    X_te, _, y_te, _ = get_gmm_svm_features(csv_path, 'test', scheme, bit_depth, num_cores=num_cores)
    
    # Train UBM
    print("Training UBM...")
    all_frames = np.vstack(X_tr)
    sub_idx = np.random.choice(all_frames.shape[0], size=int(all_frames.shape[0]*0.2), replace=False)
    ubm_data = all_frames[sub_idx]
    
    ubm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=20, random_state=42, reg_covar=1e-2)
    ubm.fit(ubm_data)
    
    # Adapt GMMs
    print("Adapting GMMs...")
    dr_gmms = {}
    for class_id, class_name in enumerate(names):
        class_frames = np.vstack([X_tr[i] for i in range(len(y_tr)) if y_tr[i] == class_id])
        gmm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=10, 
                              warm_start=True, weights_init=ubm.weights_, 
                              means_init=ubm.means_, precisions_init=ubm.precisions_,
                              reg_covar=1e-2)
        gmm.fit(class_frames)
        dr_gmms[class_id] = gmm
        
    # Evaluate
    print("Evaluating...")
    y_pred = []
    for test_idx in range(len(X_te)):
        scores = [dr_gmms[c].score(X_te[test_idx]) for c in range(8)]
        y_pred.append(np.argmax(scores))
        
    acc = accuracy_score(y_te, y_pred)
    print(f">>> Accuracy: {acc * 100:.2f}% <<<")
    save_experiment_results(y_te, y_pred, names, acc, exp_name)
    return acc

def run_svm(bit_depth, scheme, csv_path="data/timit_utterances.csv", num_cores=4):
    exp_name = get_exp_name("svm", bit_depth, scheme)
    print(f"\n=== Running {exp_name.upper()} ===")
    
    # Load features
    _, X_tr, y_tr, names = get_gmm_svm_features(csv_path, 'train', scheme, bit_depth, num_cores=num_cores)
    _, X_te, y_te, _ = get_gmm_svm_features(csv_path, 'test', scheme, bit_depth, num_cores=num_cores)
    
    # Scaling
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)
    
    # Fit SVM
    print("Training SVM...")
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42)
    svm.fit(X_tr_scaled, y_tr)
    
    # Evaluate
    print("Evaluating SVM...")
    y_pred = svm.predict(X_te_scaled)
    acc = accuracy_score(y_te, y_pred)
    print(f">>> Accuracy: {acc * 100:.2f}% <<<")
    save_experiment_results(y_te, y_pred, names, acc, exp_name)
    return acc

def extract_supervector(ubm, frames):
    posteriors = ubm.predict_proba(frames)
    n_k = posteriors.sum(axis=0) + 1e-10
    adapted_means = np.dot(posteriors.T, frames) / n_k[:, np.newaxis]
    return adapted_means.flatten()

def run_ivector(bit_depth, scheme, csv_path="data/timit_utterances.csv", num_cores=4):
    exp_name = get_exp_name("ivector", bit_depth, scheme)
    print(f"\n=== Running {exp_name.upper()} ===")
    
    # Load features
    X_tr_frames, y_train, names = get_ivector_features(csv_path, 'train', scheme, bit_depth, num_cores=num_cores)
    X_te_frames, y_test, _ = get_ivector_features(csv_path, 'test', scheme, bit_depth, num_cores=num_cores)
    
    # Frame-Level PCA (209-D -> 40-D)
    print("Fitting Frame-Level PCA...")
    all_tr_frames = np.vstack(X_tr_frames)
    frame_pca = PCA(n_components=40, random_state=42)
    frame_pca.fit(all_tr_frames)
    
    # Train UBM
    print("Training UBM...")
    sub_idx = np.random.choice(all_tr_frames.shape[0], size=int(all_tr_frames.shape[0]*0.5), replace=False)
    ubm_data_pca = frame_pca.transform(all_tr_frames[sub_idx])
    ubm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=25, random_state=42, reg_covar=1e-4)
    ubm.fit(ubm_data_pca)
    
    # Extract Supervectors
    print("Extracting Supervectors...")
    X_train_sv = []
    for frames in X_tr_frames:
        X_train_sv.append(extract_supervector(ubm, frame_pca.transform(frames)))
    X_train_sv = np.array(X_train_sv)
    
    X_test_sv = []
    for frames in X_te_frames:
        X_test_sv.append(extract_supervector(ubm, frame_pca.transform(frames)))
    X_test_sv = np.array(X_test_sv)
    
    # Project to 400-D i-vectors
    print("Projecting to i-vectors...")
    n_components_ivector = min(400, X_train_sv.shape[0])
    tv_pca = PCA(n_components=n_components_ivector, random_state=42)
    X_train_ivec = tv_pca.fit_transform(X_train_sv)
    X_test_ivec = tv_pca.transform(X_test_sv)
    
    # LDA projection
    print("Applying LDA...")
    lda = LinearDiscriminantAnalysis(n_components=7)
    X_train_lda = lda.fit_transform(X_train_ivec, y_train)
    X_test_lda = lda.transform(X_test_ivec)
    
    # Train final SVM
    print("Training SVM Classifier on i-vectors...")
    scaler = StandardScaler()
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42)
    svm.fit(scaler.fit_transform(X_train_lda), y_train)
    
    # Evaluate
    y_pred = svm.predict(scaler.transform(X_test_lda))
    acc = accuracy_score(y_test, y_pred)
    print(f">>> Accuracy: {acc * 100:.2f}% <<<")
    save_experiment_results(y_test, y_pred, names, acc, exp_name)
    return acc
