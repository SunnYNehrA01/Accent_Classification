# Accent Classification under Quantized Speech - Documentation Index

**IISc Bangalore SPIRE Lab Summer Research Fellowship**
**Researcher:** Sunny Nehra (Intern 3)

## 📌 Overview

This directory contains the documentation, theoretical framework, and progress reports for **Problem Statement 3: Accent Classification**. The core objective of this research is to investigate how much phonetic and acoustic information—specifically regional dialect cues—survives when high-quality 16-bit speech audio is subjected to extreme quantization (down to 1-bit sign signals).

For technical details about running the code, feature extraction pipeline, and experiment runners, please see the [Root README](../README.md).

---

## 📂 Catalog of Documents

The files in this directory serve specific roles in guiding, documenting, and executing the research pipeline:

### 1. Progress Reports
* **[`Sunny_Nehra_SRF_Intern_Week_1.tex`](file:///e:/Docs/IISc%20SPIRE/Accent%20Classification/Project/docs/Sunny_Nehra_SRF_Intern_Week_1.tex)** (and [corresponding PDF](file:///e:/Docs/IISc%20SPIRE/Accent%20Classification/Project/docs/Sunny_Nehra_SRF_Intern.pdf))
  * **Purpose:** The active, living progress report for the fellowship.
  * **Contents:** Details the theoretical foundations, implementation pipeline, and experimental results for classical ML models (SVM, GMM-UBM, i-vector) under various quantization resolutions.
  * *Note: This document is updated incrementally as new experiment results are completed and verified.*

### 2. Task Specifications
* **[`LC_Task_Accent_Classification.pdf`](file:///e:/Docs/IISc%20SPIRE/Accent%20Classification/Project/docs/LC_Task_Accent_Classification.pdf)**
  * **Purpose:** The primary objective document for Problem Statement 3 (Accent Classification).
  * **Contents:** Outlines the specific goals for classifying 8 regional American English dialects (DR1-DR8) using the TIMIT dataset. It defines the required experimental setups (Exp 3.1 to 3.8), expected outcomes, and the focus on phoneme-aware feature analysis under 1-bit quantization.
  
* **[`LC_Task_Common.pdf`](file:///e:/Docs/IISc%20SPIRE/Accent%20Classification/Project/docs/LC_Task_Common.pdf)**
  * **Purpose:** The shared theoretical and experimental framework across all intern tasks.
  * **Contents:** Provides context on the overarching cohort project. It defines the six standardized quantization schemes (including Uniform, $\mu$-law, and A-law companding) and the shared baseline models (GMM-UBM, i-vector, SVM) used across all problem statements.

### 3. Guidelines & Research Methodology
* **[`How_to_do_research`](file:///e:/Docs/IISc%20SPIRE/Accent%20Classification/How_to_do_research/)** (Parent Directory)
  * **Purpose:** Contains reference materials for conducting rigorous empirical research.
  * **Contents:** Contains research methodology guides (`Rissanen Data Analysis.pdf` and `Tips_for_Empirical_Alignment.docx`) outlining best practices for statistical validation and alignment analyses.
