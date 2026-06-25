"""
16-Bit Stanford replication SVM experiment for Accent Classification.

This script implements the Stanford SVM baseline:
1. Samples 10 random frames from the 39-D Stanford features per utterance.
2. Trains an SVM classifier with an RBF kernel on flattened frames.
3. Classifies test utterances using majority voting across the 10 frames.
4. Saves a percentage-normalized confusion matrix.
"""

import sys
import os
import json
import numpy as np
import warnings
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import torchaudio
import torch
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

from src.data_prep.quantizer import apply_quantization
from src.experiments.stanford_gmm.stanford_feature_extractor import StanfordFeatureExtractor
import concurrent.futures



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


def get_majority_vote(predictions):
    """Calculates the most frequent prediction (mode) from predictions."""
    values, counts = np.unique(predictions, return_counts=True)
    return values[np.argmax(counts)]

def sample_10_frames(X_frames, y, num_samples=10, seed=42):
    """
    Randomly selects exactly 10 frames per utterance.
    This prevents the SVM from taking too long to train.
    """
    np.random.seed(seed)
    X_sampled = []
    y_filtered = []
    
    for i, frames in enumerate(X_frames):
        if len(frames) == 0:
            continue
            
        if len(frames) < num_samples:
            idx = np.random.choice(len(frames), size=num_samples, replace=True)
        else:
            idx = np.random.choice(len(frames), size=num_samples, replace=False)
            
        X_sampled.append(frames[idx])
        y_filtered.append(y[i])
        
    return np.array(X_sampled), np.array(y_filtered)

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
    EXP_NAME = "exp_3_1_01c_stanford_svm_16bit"
    print(f"=== {EXP_NAME.upper()} ===")
    
    X_tr_frames, y_tr, names = get_stanford_data(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/stanford_train_16b.npz", num_cores=4
    )
    X_te_frames, y_te, _ = get_stanford_data(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/stanford_test_16b.npz", num_cores=4
    )
    
    print("\n[Step 1] Sampling 10 random frames per utterance...")
    X_tr_10, y_tr_filtered = sample_10_frames(X_tr_frames, y_tr)
    X_te_10, y_te_filtered = sample_10_frames(X_te_frames, y_te)
    
    print("[Step 2] Flattening frames for Frame-Level SVM Training...")
    X_train_flat = X_tr_10.reshape(-1, 39)
    y_train_flat = np.repeat(y_tr_filtered, 10)
    
    print("[Step 3] Training Support Vector Machine (RBF Kernel)...")
    scaler = StandardScaler()
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced')
    svm.fit(scaler.fit_transform(X_train_flat), y_train_flat)
    
    print("\n[Step 4] Scoring Test Utterances via Majority Voting...")
    y_pred = []
    for i in tqdm(range(len(X_te_10)), desc="Voting"):
        scaled_test_frames = scaler.transform(X_te_10[i])
        frame_predictions = svm.predict(scaled_test_frames)
        winning_accent = get_majority_vote(frame_predictions)
        y_pred.append(winning_accent)
        
    acc = accuracy_score(y_te_filtered, y_pred)
    print(f"\n>>> STANFORD 10-FRAME SVM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    save_experiment_results(y_te_filtered, y_pred, names, acc, EXP_NAME)
