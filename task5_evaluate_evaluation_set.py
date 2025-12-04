import numpy as np
import os
from glob import glob
import re
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------- CONFIGURATION -------------------
EVAL_MFCC_FOLDER = r"C:\Users\27622\Documents\University 3.0\Speech and audio processing\Coursewrok 2\Speech-Recognition-Group-project-task-4\mfcc-coeffs-evaluation"
MODEL_PATH = r"C:\Users\27622\Documents\University 3.0\Speech and audio processing\Coursewrok 2\Models\task3_trained_models\models_iter_50.npz" 
RESULTS_DIR = "task5_results"

N_STATES = 8
MFCC_DIM = 13

os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------- Helper functions (copied from Ivan Tang in task4_VA_evaluation.py) ----------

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
    Extract numeric word label from filename.
    Your files look like: sp0w01r04_heed_mfcc.csv

    We use the 'w01' part -> 1 = heed, ..., 11 = heard.
    """
    base = os.path.basename(filename)
    m = re.search(r'[Ww](\d{1,2})', base)
    if m:
        return int(m.group(1))
    return None

def log_gaussian_pdf(x, mu, var):
    """
    Compute log probability of multivariate Gaussian with diagonal covariance.
    x: (D, T), mu: (D,), var: (D,)
    """
    D = mu.shape[0]

    if x.ndim == 1:
        x = x.reshape(-1, 1)

    diff = x - mu.reshape(-1, 1)
    log_det = np.sum(np.log(var))
    mahalanobis = np.sum((diff ** 2) / var.reshape(-1, 1), axis=0)

    log_prob = -0.5 * (D * np.log(2 * np.pi) + log_det + mahalanobis)
    return log_prob

def viterbi_decode(observations, A, means, covs):
    """
    Viterbi algorithm for most likely state sequence.
    observations: (D, T)
    """
    D, T = observations.shape
    N = A.shape[0]

    log_A = np.log(A + 1e-300)

    # log emission probabilities: shape (T, N)
    log_emission = np.zeros((T, N))
    for i in range(N):
        log_emission[:, i] = log_gaussian_pdf(observations, means[i], covs[i])

    log_delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)

    # initial state is always state 0
    log_pi = np.full(N, -np.inf)
    log_pi[0] = 0.0

    log_delta[0] = log_pi + log_emission[0]

    for t in range(1, T):
        for j in range(N):
            scores = log_delta[t-1] + log_A[:, j]
            psi[t, j] = np.argmax(scores)
            log_delta[t, j] = scores[psi[t, j]] + log_emission[t, j]

    log_prob = np.max(log_delta[-1])
    best_path = np.zeros(T, dtype=int)
    best_path[-1] = np.argmax(log_delta[-1])

    for t in range(T-2, -1, -1):
        best_path[t] = psi[t+1, best_path[t+1]]

    return log_prob, best_path

def plot_confusion_matrix(true_labels, predicted_labels, word_indices, save_name):
    n_words = len(word_indices)
    conf_matrix = np.zeros((n_words, n_words), dtype=int)

    # map 1..11 -> 0..10 for indexing
    label_to_idx = {label: i for i, label in enumerate(sorted(word_indices))}

    for true, pred in zip(true_labels, predicted_labels):
        i = label_to_idx[true]
        j = label_to_idx[pred]
        conf_matrix[i, j] += 1

    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix,
                annot=True, fmt='d', cmap='Blues',
                xticklabels=sorted(word_indices),
                yticklabels=sorted(word_indices))
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title("Confusion matrix – team's evaluation set")
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, save_name)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {out_path}")
    plt.close()

# ------------------- Task 5: evaluation on supplied test data -------------------

def evaluate_evaluation_set():
    print("="*60)
    print("Task 5: Evaluation on supplied test (evaluation) set")
    print("="*60)

    # Load the trained models
    print(f"Loading models from {MODEL_PATH}")
    model_data = np.load(MODEL_PATH, allow_pickle=True)

    word_models = {}
    word_indices = set()

    for k in model_data.files:
        if k.startswith("word_") and k.endswith("_A"):
            idx = int(k.split("_")[1])
            word_indices.add(idx)

    for idx in word_indices:
        word_models[idx] = {
            "A":    model_data[f"word_{idx}_A"],
            "means": model_data[f"word_{idx}_means"],
            "covs":  model_data[f"word_{idx}_covs"],
        }

    print(f"Loaded {len(word_models)} HMMs.")

    # Collect the evaluation files
    eval_files = sorted(glob(os.path.join(EVAL_MFCC_FOLDER, "*_mfcc.csv")))
    print(f"Found {len(eval_files)} evaluation MFCC files.")

    true_labels = []
    predicted_labels = []

    # Main evaluation loop (Viterbi)
    for filepath in eval_files:
        true_label = extract_word_label(filepath)
        if true_label is None:
            continue

        obs = load_mfcc_file(filepath)

        best_score = -np.inf
        best_word = None

        for w_idx, model in word_models.items():
            score, _ = viterbi_decode(obs,
                                      model["A"],
                                      model["means"],
                                      model["covs"])
            if score > best_score:
                best_score = score
                best_word = w_idx

        true_labels.append(true_label)
        predicted_labels.append(best_word)

    # Computing Accuracy
    total = len(true_labels)
    correct = sum(1 for t, p in zip(true_labels, predicted_labels) if t == p)
    accuracy = 100.0 * correct / total if total > 0 else 0.0
    print(f"\nOverall accuracy on evaluation set: {accuracy:.2f}% "
          f"({correct}/{total} correct)")

    # Displaying Confusion matrix
    plot_confusion_matrix(true_labels,
                          predicted_labels,
                          list(word_indices),
                          "confusion_eval.png")

if __name__ == "__main__":
    evaluate_evaluation_set()
