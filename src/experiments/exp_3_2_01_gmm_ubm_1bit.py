import os
import numpy as np
from tqdm import tqdm
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score

# Reuse the heavy lifting functions from the 16-bit script
from src.experiments.exp_3_1_01_gmm_ubm_16bit import get_gmm_data, save_experiment_results

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support() 
    
    EXP_NAME = "exp_3_2_01_gmm_ubm_1bit"
    print(f"=== {EXP_NAME.upper()} ===")
    
    # Scheme 1, 1-Bit Data
    X_tr_frames, y_tr, names = get_gmm_data("data/timit_utterances.csv", 'train', 1, 1, "data/results/gmm_train_1b.npz")
    X_te_frames, y_te, _ = get_gmm_data("data/timit_utterances.csv", 'test', 1, 1, "data/results/gmm_test_1b.npz")
    
    print("\n[Step 1] Training 128-Gaussian UBM on 1-Bit Data...")
    all_frames = np.vstack(X_tr_frames)
    sub_idx = np.random.choice(all_frames.shape[0], size=int(all_frames.shape[0]*0.2), replace=False)
    ubm_data = all_frames[sub_idx]
    
    ubm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=20, random_state=42)
    ubm.fit(ubm_data)
    
    print("[Step 2] Adapting UBM into 8 Dialect-Specific GMMs...")
    dr_gmms = {}
    for class_id, class_name in enumerate(names):
        class_frames = np.vstack([X_tr_frames[i] for i in range(len(y_tr)) if y_tr[i] == class_id])
        gmm = GaussianMixture(n_components=128, covariance_type='diag', max_iter=10, 
                              warm_start=True, weights_init=ubm.weights_, 
                              means_init=ubm.means_, precisions_init=ubm.precisions_)
        gmm.fit(class_frames)
        dr_gmms[class_id] = gmm
        
    print("\n[Step 3] Scoring 1-Bit Test Utterances...")
    y_pred = []
    for test_idx in tqdm(range(len(X_te_frames)), desc="Scoring"):
        scores = [dr_gmms[c].score(X_te_frames[test_idx]) for c in range(8)]
        y_pred.append(np.argmax(scores))
        
    acc = accuracy_score(y_te, y_pred)
    print(f"\n>>> 1-BIT GMM-UBM ACCURACY: {acc * 100:.2f}% <<<\n")
    
    save_experiment_results(y_te, y_pred, names, acc, EXP_NAME)