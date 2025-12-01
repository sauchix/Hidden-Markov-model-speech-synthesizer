# %%

import numpy as np
import os
from glob import glob
import re
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import csv

# ==================== CONFIGURATION ====================
# Paths - ADJUST THESE TO MATCH YOUR FILE STRUCTURE
DEV_MFCC_FOLDER = "mfcc-coeffs-development"
EVAL_MFCC_FOLDER = "mfcc-coeffs-evaluation"
INIT_MODEL_PATH = "hmm_init_task2.npz"  # or hmm_init_task2_kmeans.npz
OUTPUT_DIR = "task3_trained_models"
RESULTS_DIR = "task3_results"
MODEL_PATH = "task3_trained_models/models_iter_15.npz"
RESULTS_DIR = "task4_results"

# Model parameters
N_STATES = 8
MFCC_DIM = 13
N_ITERATIONS = 15

# Variance floor will be loaded from init file
# ======================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Utility functions

def load_mfcc_file(path):
    """
    Load MFCC file and ensure shape is (13, T)
    where T is the number of frames
    """
    arr = np.loadtxt(path, delimiter=',')
    
    if arr.ndim == 1:
        if arr.size == MFCC_DIM:
            return arr.reshape(MFCC_DIM, 1)
        else:
            raise ValueError(f"Unexpected 1D array size: {arr.size}")
    
    # Ensure shape is (13, T)
    if arr.shape[0] == MFCC_DIM:
        return arr
    elif arr.shape[1] == MFCC_DIM:
        return arr.T
    else:
        raise ValueError(f"Cannot determine MFCC orientation: shape {arr.shape}")
    
def extract_word_label(filename):
    """
    Extract word label from filename
    Format: spXXa_wYY_<word>_mfcc.csv
    Returns: word index (1-11)
    """
    base = os.path.basename(filename)
    m = re.search(r'[Ww](\d{1,2})', base)
    if m:
        return int(m.group(1))
    return None

def log_gaussian_pdf(x, mu, var):
    """
    Compute log probability of multivariate Gaussian with diagonal covariance
    
    Args:
        x: observation vector (D,) or (D, T)
        mu: mean vector (D,)
        var: variance vector (D,) - diagonal entries
    
    Returns:
        log probability (scalar or (T,))
    """
    D = mu.shape[0]
    
    # Handle single observation or batch
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    
    # Compute log probability for each frame
    # log N(x|mu,Σ) = -0.5 * [D*log(2π) + log|Σ| + (x-mu)ᵀΣ⁻¹(x-mu)]
    
    diff = x - mu.reshape(-1, 1)  # (D, T)
    log_det = np.sum(np.log(var))
    mahalanobis = np.sum((diff ** 2) / var.reshape(-1, 1), axis=0)  # (T,)
    
    log_prob = -0.5 * (D * np.log(2 * np.pi) + log_det + mahalanobis)
    
    return log_prob

def viterbi_decode(observations, A, means, covs):
    """
    Viterbi algorithm for finding most likely state sequence
    
    Args:
        observations: (D, T) MFCC features
        A: (N, N) transition matrix
        means: (N, D) state means
        covs: (N, D) state variances
    
    Returns:
        log_prob: log probability of best path
        best_path: (T,) array of state indices
    """
    D, T = observations.shape
    N = A.shape[0]
    
    # Pre-compute log probabilities
    log_A = np.log(A + 1e-300)
    
    # Compute log emission probabilities
    log_emission = np.zeros((T, N))
    for i in range(N):
        log_emission[:, i] = log_gaussian_pdf(observations, means[i], covs[i])
    
    # Viterbi variables
    log_delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)
    
    # Initialization
    log_pi = np.full(N, -np.inf)
    log_pi[0] = 0.0
    log_delta[0] = log_pi + log_emission[0]
    
    # Recursion
    for t in range(1, T):
        for j in range(N):
            scores = log_delta[t-1] + log_A[:, j]
            psi[t, j] = np.argmax(scores)
            log_delta[t, j] = scores[psi[t, j]] + log_emission[t, j]
    
    # Termination
    log_prob = np.max(log_delta[-1])
    best_path = np.zeros(T, dtype=int)
    best_path[-1] = np.argmax(log_delta[-1])
    
    # Backtracking
    for t in range(T-2, -1, -1):
        best_path[t] = psi[t+1, best_path[t+1]]
    
    return log_prob, best_path

def plot_confusion_matrix(true_labels, predicted_labels, word_indices):
    """
    Plot confusion matrix
    """
    # Create confusion matrix
    n_words = len(word_indices)
    conf_matrix = np.zeros((n_words, n_words), dtype=int)
    
    label_to_idx = {label: i for i, label in enumerate(sorted(word_indices))}
    
    for true, pred in zip(true_labels, predicted_labels):
        i = label_to_idx[true]
        j = label_to_idx[pred]
        conf_matrix[i, j] += 1
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=sorted(word_indices),
                yticklabels=sorted(word_indices))
    plt.xlabel('Predicted Word')
    plt.ylabel('True Word')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    save_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    plt.close()


# Further evaluation on development set

def further_evaluation():
    print("=" * 70)
    print("Task 4: Further evaluation on development data")
    print("=" * 70)

    # Find all 15 model files
    all_model_files = sorted(glob(os.path.join("task3_trained_models", "models_iter_*.npz")))
    accuracy_history = []
    print(f"Calculating history for {len(all_model_files)} iterations...")
    
    test_files = glob(os.path.join(DEV_MFCC_FOLDER, "*_mfcc.csv"))
    
    for m_path in all_model_files:
        # Load the model
        m_data = np.load(m_path, allow_pickle=True)
        iter_models = {}
        for k in m_data.files:
            if k.startswith('word_') and k.endswith('_A'):
                idx = int(k.split('_')[1])
                iter_models[idx] = {
                    'A': m_data[f'word_{idx}_A'],
                    'means': m_data[f'word_{idx}_means'],
                    'covs': m_data[f'word_{idx}_covs']
                }
        
        # Run a 'Quiet' Test just to get the score
        correct = 0
        total = 0
        for f in test_files:
            lbl = extract_word_label(f)
            if lbl is None: continue
            obs = load_mfcc_file(f)
            
            # Fast Viterbi check
            best_s = -np.inf
            best_w = None
            for w_idx, mod in iter_models.items():
                s, _ = viterbi_decode(obs, mod['A'], mod['means'], mod['covs'])
                if s > best_s: best_s = s; best_w = w_idx
            if best_w == lbl: correct += 1
            total += 1
            
        acc = (correct/total)*100 if total > 0 else 0
        it_num = int(re.search(r'iter_(\d+)', m_path).group(1))
        
        accuracy_history.append((it_num, acc)) 
        print(f"Iter {it_num}: {acc:.2f}%")


    print(f"Loading models from: {MODEL_PATH}")
    model_data = np.load(MODEL_PATH, allow_pickle= True)

    word_models = {}
    all_keys = sorted(model_data.files)
    word_indices = set()
    for k in all_keys:
        if k.startswith('word') and k.endswith('_A'):
            idx = int(k.split('_')[1])      # Extracting ids
            word_indices.add(idx)

    for word_idx in word_indices:
        word_models[word_idx] = {
            'A': model_data[f'word_{word_idx}_A'],
            'means': model_data[f'word_{word_idx}_means'],
            'covs': model_data[f'word_{word_idx}_covs']
        }
        print(f"Loaded {len(word_models)} HMM models.")
    
    per_word_stats = {idx: {'total': 0, 'correct': 0} for idx in word_indices}

    true_labels = []
    predicted_labels = []
    error_list = []

    test_files = glob(os.path.join(DEV_MFCC_FOLDER, "*_mfcc.csv"))
    print(f"Found {len(test_files)} evaluation files.")

    # Evaluation loop
    for filepath in tqdm(test_files, desc = 'Running Viterbi'):
        true_label = extract_word_label(filepath)
        if true_label is None:
            continue

        obs = load_mfcc_file(filepath)
        best_score = -np.inf
        best_word = None
        all_scores = []

        for word_idx, model in word_models.items():
            score, _ = viterbi_decode(obs, model['A'], model['means'], model['covs'])
            all_scores.append((word_idx, score))

            if score > best_score:
                best_score = score
                best_word = word_idx
        
        all_scores.sort(key = lambda x: x[1], reverse = True)
        runner_up = all_scores[1][0]
        margin = all_scores[0][1] - all_scores[1][1]

        true_labels.append(true_label)
        predicted_labels.append(best_word)

        per_word_stats[true_label]['total'] += 1
        if best_word == true_label:
            per_word_stats[true_label]['correct'] += 1
        
        print("\n " + "="*40)
        print("="*40)

        # Overall Accuracy
        total_files = len(true_labels)
        total_correct = sum(1 for t, p in zip(true_labels, predicted_labels) if t == p)
        accuracy = (total_correct / total_files) * 100
        print(f"Overall Accuracy: {accuracy:.2f}%")

        # Per-Word Accuracy
        print("\n --- Accuracy by Word ---")
        print(f"{'Word ID': <10} | {'Accuracy': <10} | {'Misses': <10}")
        print("-"*35)

        word_map = {1:"Heed", 2:"Hid", 3:"Head", 4:"Had", 5:"Hard", 6:"Hud", 7:"Hod", 8:"Hoard", 9:"Hood", 10:"Who'd", 11:"Heard"}

        for idx in sorted(word_indices):
            stats = per_word_stats[idx]
            if stats['total'] > 0:
                acc = (stats['correct'] / stats['total'] * 100)
                misses = stats['total'] - stats['correct']
                name = word_map.get(idx, str(idx))
                print(f"{name:<10} | {acc:6.2f}% | {misses:<10}")

        log_path = os.path.join(RESULTS_DIR, "error_analysis.txt")
        with open(log_path, "w") as f:
            f.write(f"Overall Accuracy: {accuracy:.2f}%\n")
            f.write("="*50 + "\n")
            f.write("Error List (Files that failed) \n")
            for err in error_list:
                true_name = word_map.get(err['true'], str(err['true']))
                pred_name = word_map.get(err['pred'], str(err['pred']))
                f.write(f"File: {err['file']}\n")
                f.write(f"True: {true_name} | Pred: {pred_name}\n")
                f.write(f"Margin of error: {err['margin']:.4f}")

        print(f"Saved error list to {log_path}")

        print("Generating Confusion Matrix")
        plot_confusion_matrix(true_labels, predicted_labels, list(word_indices))

        iterations = [x[0] for x in accuracy_history]
        accuracies = [x[1] for x in accuracy_history]

        # 2. Plot
        plt.figure(figsize=(10, 6))
        plt.plot(iterations, accuracies, marker='o', linewidth=2, color='blue')

        # 3. Label
        plt.title("Model Convergence: Accuracy on Development Set")
        plt.xlabel("Training Iteration")
        plt.ylabel("Accuracy (%)")
        plt.grid(True)
        plt.xticks(range(1, 16)) 

        # 4. Save
        os.makedirs("task4_results", exist_ok=True)
        plt.savefig("task4_results/accuracy_convergence.png")
        print("Convergence graph saved!")

        

if __name__ == "__main__":
    further_evaluation()

