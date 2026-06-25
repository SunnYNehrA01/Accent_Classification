# Accent Classification under Quantized Speech

This repository contains the codebase, experiments, and documentation for investigating **Accent Classification** of regional American English dialects using speech signals subjected to varying levels of audio quantization (1-bit, 2-bit, 4-bit, 8-bit, and 16-bit baselines).

This project is part of a research cohort at the **IISc Bangalore SPIRE Lab** focusing on the survival of phonetic and acoustic information under extreme signal degradation.

---

## 📂 Repository Structure

```
├── data/
│   ├── TIMIT_LDC93S1/          # Original TIMIT Dataset (LDC93S1)
│   ├── results/                # Cached feature files (.npz) to speed up training
│   ├── timit_utterances.csv    # Automatically generated dataset metadata mappings
│   └── timit_metadata.py       # Helper scripts for TIMIT labels
│
├── docs/
│   ├── README.md               # Catalog of reference papers, reports, and PDFs
│   ├── LC_Task_Common.pdf      # Cohort shared theoretical framework
│   ├── LC_Task_Accent_Classification.pdf # Specific task description
│   └── Sunny_Nehra_SRF_Intern_Week_1.tex  # Main LaTeX research report
│
├── experiments/                # REORGANIZED: All experiment scripts
│   ├── 1_bit/
│   │   ├── GMM_UBM/            # Gaussian Mixture Model - Universal Background Model
│   │   ├── SVM/                # Support Vector Machine (129-D utterance vector)
│   │   ├── i_vector/           # i-vector + LDA + SVM baseline
│   │   └── ECAPA_TDNN/         # Deep Learning baseline (to be implemented)
│   ├── 2_bit/
│   │   └── ...                 # Experiments for 2-bit quantization
│   ├── 4_bit/
│   │   └── ...                 # Experiments for 4-bit quantization
│   ├── 8_bit/
│   │   └── ...                 # Experiments for 8-bit quantization
│   └── 16_bit/
│       └── ...                 # Experiments for 16-bit baseline reference
│
├── output_results/             # Evaluation artifacts
│   ├── confusion_matrices/     # Generated normalized confusion matrices (PNGs)
│   └── metrics/                # Accuracy, Macro F1, and classification reports (JSONs)
│
├── src/
│   ├── data_prep/              # Core preprocessing pipeline
│   │   ├── 01_build_csv.py     # Generates dataset metadata CSV
│   │   ├── dataset.py          # PyTorch dataset with on-the-fly quantization
│   │   ├── quantizer.py        # 6 core quantization schemes
│   │   ├── samplers.py         # Weighted sampler for dialect class balancing
│   │   ├── feature_extractor_cpu.py # Handcrafted 129-D feature extractor
│   │   └── feature_extractor_gpu.py # GPU-accelerated feature extractor
│   │
│   └── models/                 # Model definition shells
│       ├── baselines.py
│       └── gmm_ubm.py
│
├── requirements.txt            # Python environment dependencies
└── timit_env/                  # Local virtual environment
```

---

## 🎙️ Core Processing & Feature Extraction Pipeline

### 1. Preprocessing & Data Wrangling
* **`src/data_prep/01_build_csv.py`**: Walks the TIMIT dataset tree, extracts metadata (usage, speaker, dialect region, paths to waveform and transcription files), maps speaker IDs using `DOC/SPKRINFO.TXT`, and compiles a unified lookup table in `data/timit_utterances.csv`.
* **`src/data_prep/samplers.py`**: Computes sampling weights to address the severe class imbalance in TIMIT (e.g., matching the abundance of Southern dialects (DR5) with the scarcity of NYC dialects (DR6)).

### 2. Audio Quantization Engine
* **`src/data_prep/quantizer.py`**: Implements 6 core quantization and companding schemes applied on-the-fly to PyTorch tensors during data loading:
  1. **1-Bit Sign Quantization:** Discards all amplitude information, returning a binary sequence in $\{+1.0, -1.0\}$ using zero as the decision boundary.
  2. **Uniform Mid-Tread Quantization:** Standard linear PCM quantization with a step size of $\Delta = 2^{1-B}$.
  3. **$\mu$-Law Companding:** ITU-T G.711 standard. Logarithmically compresses amplitude prior to uniform quantization, expanding it back afterwards to match logarithmic human auditory resolution.
  4. **A-Law Companding:** ITU-T G.711 standard. Utilizes piecewise companding that is linear near the origin and logarithmic elsewhere.
  5. **Logarithmic (Base-2) Quantization:** Non-linear reference scheme allocating finer resolution to louder edges and coarser resolution near zero.
  6. **16-Bit Clean Reference:** Retains the original uncompressed waveform.

### 3. Feature Extraction
* **`src/data_prep/feature_extractor_cpu.py`**: Extracts the 10 core acoustic and phonetic features from waveforms on CPU using Librosa:
  1. **Log-Mel Filterbanks** (80 dimensions)
  2. **MFCCs + $\Delta$ + $\Delta\Delta$** (120 dimensions)
  3. **Zero-Crossing Rate (ZCR)** (1 dimension)
  4. **Spectral Centroid** (1 dimension)
  5. **Spectral Rolloff** (1 dimension)
  6. **Pitch (YIN Pitch Tracker)** (1 dimension)
  7. **Energy Envelope (RMS)** (1 dimension)
  8. **Spectral Flux** (1 dimension)
  9. **Speaking Rate** (1 dimension)
  10. **Pause Rate & Pause Duration** (2 dimensions)
  
  *Aggregated 1D SVM Vector:* Mel/temporal averages concatenated into a **129-dimensional utterance vector**.
  
* **`src/data_prep/feature_extractor_gpu.py`**: Identical feature extraction structure leveraging PyTorch and GPU-accelerated implementations where applicable.

---

## 📈 Experimental Protocols & Workflow

All experiment runs follow a three-phase workflow:
1. **Phase 1: Implementation Plan:** Write and review the step-by-step experiment architecture.
2. **Phase 2: Execution:** Implement the script and run training/evaluation, generating:
   - Normalized confusion matrix PNGs showing percentage distributions in `output_results/confusion_matrices/`.
   - Metrics JSONs containing accuracy, F1-scores, and per-class reports in `output_results/metrics/`.
3. **Phase 3: Reporting:** Update the LaTeX report `docs/Sunny_Nehra_SRF_Intern_Week_1.tex` with tables and findings.

To run an experiment, activate the virtual environment and execute the corresponding runner:
```powershell
# Activate Environment
.\timit_env\Scripts\activate

# Run GMM-UBM 16-bit Baseline
python -m experiments.16_bit.GMM_UBM.run_gmm_ubm_16bit
```
