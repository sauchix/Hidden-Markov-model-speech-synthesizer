# README - Task 2: HMM Initialization & Task 3 Instructions

This folder contains all scripts, data files, and outputs produced for **Task 2 : HMM Model Initialization** of the EEEM030 Speech Recognition Group Coursework.  
These outputs form the starting point for **Task 3: HMM Training & Decoding**.

---

## 1. Task 2 Summary

All MFCC feature files were taken from:

```
mfcc-coeffs-development/
```

The following steps were completed.

### 1.1 Global MFCC Statistics  
All MFCC frames were stacked to compute:

- **Global mean vector** (13-dim)  
- **Global variance vector** (13-dim)  
- **Variance floor:** `global_var * 0.01`

These values initialize Gaussian observation PDFs.

---

### 1.2 State Duration (τ) & Transition Matrix (A)

- Average frames per file: **53.6364**  
- HMM states: **8**  
- Frames per state: **τ = 6.7045**

Self-loop probability:

```
a_ii = 0.8392062245
a_i,i+1 = 0.1607937755
```

A left-to-right (Bakis) **8×8** transition matrix was created with:

- Self-loop on diagonal  
- Forward probability to next state  
- Last row = exit state (all zeros)

---

### 1.3 Flat-Start Initialization

Each of the 11 keyword models was initialized with:

- State means = `global_mean`  
- State variances = `global_var` (floored)  
- Transition matrix = A  

Saved as:

```
hmm_init_task2.npz
```

---

### 1.4 K-Means State Initialization (Improved)

For each keyword:

- Frames clustered into **8 clusters**  
- Centroids sorted by temporal position  
- Per-cluster diagonal covariance calculated  
- Variance floor applied  

Saved as:

```
hmm_init_task2_kmeans.npz
task2_kmeans_figures/
```

This initialization typically improves Baum–Welch convergence.

---

### 1.5 Task 2 Output Files

```
task-2/
├── task2_init_compute.py
├── hmm_init_task2.npz
├── hmm_init_task2_kmeans.npz
├── dev_file_list.csv
├── per_word_stats.csv
├── task2_figures/
└── task2_kmeans_figures/
```

These are ready for inclusion in the technical report.

---

## 2. Instructions for Task-3 Teammate

Task-3 consists of:

- Forward algorithm  
- Backward algorithm  
- γ (gamma) and ξ (xi) calculations  
- Baum–Welch re-estimation  
- Viterbi decoding  
- Confusion matrix generation

### 2.1 Load Initial HMM Parameters

```python
import numpy as np

# Choose flat-start or K-means
data = np.load("task-2/hmm_init_task2.npz", allow_pickle=True)
# data = np.load("task-2/hmm_init_task2_kmeans.npz", allow_pickle=True)

A = data["init_A"]              # (8,8)
means = data["init_means"]      # (8,13)
covs = data["init_covs"]        # (8,13)
var_floor = data["variance_floor"]
```

For K-means per-word models:

```python
centroids = data["key_1_centroids"]    # example for word index 1
covs = data["key_1_covs"]
```

---

### 2.2 Load MFCC Features

```python
import numpy as np
import glob

dev_files = glob.glob("mfcc-coeffs-development/*.csv")

mfcc_list = []
for f in dev_files:
    arr = np.loadtxt(f, delimiter=',')
    if arr.shape[0] == 13:   # if (13,T)
        arr = arr.T
    mfcc_list.append(arr)    # (T,13)
```

---


## 3. Folder Structure for GitHub

```
task-2/
    README.md
    hmm_init_task2.npz
    hmm_init_task2_kmeans.npz
    dev_file_list.csv
    per_word_stats.csv
    task2_figures/
    task2_kmeans_figures/
```

---
