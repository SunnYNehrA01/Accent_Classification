import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import json
import numpy as np
import warnings
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

warnings.filterwarnings('ignore')

# We can reuse the exact data loading function from your GMM script!
from src.experiments.stanford_gmm.exp_3_1_01b_stanford_gmm_16bit import get_stanford_data

def get_majority_vote(predictions):
    """Calculates the most frequent prediction (mode) from an array of 10 frame votes."""
    values, counts = np.unique(predictions, return_counts=True)
    return values[np.argmax(counts)]

def sample_10_frames(X_frames, y, num_samples=10, seed=42):
    """
    Stanford CS229 Method: Randomly selects exactly 10 frames per utterance.
    This prevents the SVM from taking 2 weeks to train.
    """
    np.random.seed(seed)
    X_sampled = []
    y_filtered = []
    
    for i, frames in enumerate(X_frames):
        if len(frames) == 0:
            continue  # Skip entirely silent audio files
            
        if len(frames) < num_samples:
            # If the file is extremely short, sample with replacement
            idx = np.random.choice(len(frames), size=num_samples, replace=True)
        else:
            # Standard random sampling without replacement
            idx = np.random.choice(len(frames), size=num_samples, replace=False)
            
        X_sampled.append(frames[idx])
        y_filtered.append(y[i])
        
    return np.array(X_sampled), np.array(y_filtered)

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
    EXP_NAME = "exp_3_1_01c_stanford_svm_16bit"
    print(f"=== {EXP_NAME.upper()} ===")
    
    # 1. Load the exact same 39-D features we extracted for the GMM
    X_tr_frames, y_tr, names = get_stanford_data(
        "data/timit_utterances.csv", 'train', 6, 16, "data/results/stanford_train_16b.npz"
    )
    X_te_frames, y_te, _ = get_stanford_data(
        "data/timit_utterances.csv", 'test', 6, 16, "data/results/stanford_test_16b.npz"
    )
    
    # 2. Extract exactly 10 frames per utterance
    print("\n[Step 1] Sampling 10 random frames per utterance...")
    X_tr_10, y_tr_filtered = sample_10_frames(X_tr_frames, y_tr)
    X_te_10, y_te_filtered = sample_10_frames(X_te_frames, y_te)
    
    # 3. Flatten the training data for the SVM
    # The SVM doesn't know about "utterances", it just sees thousands of isolated 39-D frames.
    print("[Step 2] Flattening frames for Frame-Level SVM Training...")
    X_train_flat = X_tr_10.reshape(-1, 39)                 # Shape: (Num_Utterances * 10, 39)
    y_train_flat = np.repeat(y_tr_filtered, 10)            # Repeat each label 10 times
    
    # 4. Train the SVM
    print("[Step 3] Training Support Vector Machine (RBF Kernel)...")
    scaler = StandardScaler()
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced')
    svm.fit(scaler.fit_transform(X_train_flat), y_train_flat)
    
    # 5. Testing via Majority Voting
    print("\n[Step 4] Scoring Test Utterances via Majority Voting...")
    y_pred = []
    
    for i in tqdm(range(len(X_te_10)), desc="Voting"):
        # Scale the 10 frames for this specific utterance
        scaled_test_frames = scaler.transform(X_te_10[i])
        
        # Ask the SVM to guess the accent for all 10 frames individually
        frame_predictions = svm.predict(scaled_test_frames)
        
        # The accent with the most votes wins the whole file
        winning_accent = get_majority_vote(frame_predictions)
        y_pred.append(winning_accent)
        
    acc = accuracy_score(y_te_filtered, y_pred)
    print(f"\n>>> STANFORD 10-FRAME SVM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    save_experiment_results(y_te_filtered, y_pred, names, acc, EXP_NAME)
    