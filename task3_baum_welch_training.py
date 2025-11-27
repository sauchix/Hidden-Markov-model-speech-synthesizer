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

# Model parameters
N_STATES = 8
MFCC_DIM = 13
N_ITERATIONS = 15

# Variance floor will be loaded from init file
# ======================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ==================== UTILITY FUNCTIONS ====================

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


# ==================== FORWARD ALGORITHM (3a) ====================

def forward_algorithm(observations, A, means, covs):
    """
    Forward algorithm with log-space computation to prevent underflow
    
    Args:
        observations: (D, T) array of MFCC features
        A: (N, N) transition matrix
        means: (N, D) state means
        covs: (N, D) state variances (diagonal)
    
    Returns:
        log_alpha: (T, N) log forward probabilities
        log_likelihood: scalar log P(O|λ)
    """
    D, T = observations.shape
    N = A.shape[0]
    
    # Pre-compute log transition probabilities
    # Add small epsilon to avoid log(0)
    log_A = np.log(A + 1e-300)
    
    # Initialize
    log_alpha = np.zeros((T, N))
    
    # Initial state probabilities (uniform for first state, -inf for others)
    log_pi = np.full(N, -np.inf)
    log_pi[0] = 0.0  # Start in state 0 with probability 1
    
    # Compute log emission probabilities for all states and frames
    log_emission = np.zeros((T, N))
    for i in range(N):
        log_emission[:, i] = log_gaussian_pdf(observations, means[i], covs[i])
    
    # Forward recursion in log space
    # t = 0
    log_alpha[0] = log_pi + log_emission[0]
    
    # t = 1 to T-1
    for t in range(1, T):
        for j in range(N):
            # log α(t,j) = log Σ_i α(t-1,i) * a_ij * b_j(o_t)
            # = log Σ_i exp[log α(t-1,i) + log a_ij] + log b_j(o_t)
            
            log_terms = log_alpha[t-1] + log_A[:, j]
            log_alpha[t, j] = logsumexp(log_terms) + log_emission[t, j]
    
    # Total log likelihood
    log_likelihood = logsumexp(log_alpha[-1])
    
    return log_alpha, log_likelihood


def logsumexp(log_values):
    """
    Numerically stable log-sum-exp
    log(Σ exp(x_i)) = log_max + log(Σ exp(x_i - log_max))
    """
    log_max = np.max(log_values)
    if np.isinf(log_max):
        return -np.inf
    return log_max + np.log(np.sum(np.exp(log_values - log_max)))


# ==================== BACKWARD ALGORITHM (3b) ====================

def backward_algorithm(observations, A, means, covs):
    """
    Backward algorithm with log-space computation
    
    Args:
        observations: (D, T) array of MFCC features
        A: (N, N) transition matrix
        means: (N, D) state means
        covs: (N, D) state variances (diagonal)
    
    Returns:
        log_beta: (T, N) log backward probabilities
    """
    D, T = observations.shape
    N = A.shape[0]
    
    # Pre-compute log transition probabilities
    log_A = np.log(A + 1e-300)
    
    # Initialize
    log_beta = np.zeros((T, N))
    
    # Compute log emission probabilities
    log_emission = np.zeros((T, N))
    for i in range(N):
        log_emission[:, i] = log_gaussian_pdf(observations, means[i], covs[i])
    
    # Backward recursion in log space
    # t = T-1 (final time): β(T-1, i) = 1 for all i
    log_beta[-1] = 0.0  # log(1) = 0
    
    # t = T-2 down to 0
    for t in range(T-2, -1, -1):
        for i in range(N):
            # log β(t,i) = log Σ_j a_ij * b_j(o_{t+1}) * β(t+1,j)
            # = log Σ_j exp[log a_ij + log b_j(o_{t+1}) + log β(t+1,j)]
            
            log_terms = log_A[i, :] + log_emission[t+1] + log_beta[t+1]
            log_beta[t, i] = logsumexp(log_terms)
    
    return log_beta


# ==================== OCCUPATION LIKELIHOODS γ (3c) ====================

def compute_gamma(log_alpha, log_beta):
    """
    Compute occupation likelihoods γ(t,i)
    γ(t,i) = P(q_t = i | O, λ) = α(t,i)β(t,i) / P(O|λ)
    
    In log space:
    log γ(t,i) = log α(t,i) + log β(t,i) - log P(O|λ)
    
    Args:
        log_alpha: (T, N) log forward probabilities
        log_beta: (T, N) log backward probabilities
    
    Returns:
        gamma: (T, N) occupation probabilities (in normal space)
    """
    T, N = log_alpha.shape
    
    # Compute log γ
    log_gamma = log_alpha + log_beta
    
    # Normalize: subtract log P(O|λ) = log Σ_i α(T-1,i)
    # For numerical stability, use logsumexp at each time step
    for t in range(T):
        log_gamma[t] -= logsumexp(log_gamma[t])
    
    # Convert to normal space
    gamma = np.exp(log_gamma)
    
    return gamma


# ==================== TRANSITION LIKELIHOODS ξ (3d) ====================

def compute_xi(observations, A, means, covs, log_alpha, log_beta):
    """
    Compute transition likelihoods ξ(t,i,j)
    ξ(t,i,j) = P(q_t=i, q_{t+1}=j | O, λ)
             = α(t,i) * a_ij * b_j(o_{t+1}) * β(t+1,j) / P(O|λ)
    
    In log space:
    log ξ(t,i,j) = log α(t,i) + log a_ij + log b_j(o_{t+1}) + log β(t+1,j) - log P(O|λ)
    
    Args:
        observations: (D, T) MFCC features
        A: (N, N) transition matrix
        means: (N, D) state means
        covs: (N, D) state variances
        log_alpha: (T, N) log forward probabilities
        log_beta: (T, N) log backward probabilities
    
    Returns:
        xi: (T-1, N, N) transition probabilities
    """
    D, T = observations.shape
    N = A.shape[0]
    
    # Pre-compute log values
    log_A = np.log(A + 1e-300)
    
    # Compute log emission probabilities
    log_emission = np.zeros((T, N))
    for i in range(N):
        log_emission[:, i] = log_gaussian_pdf(observations, means[i], covs[i])
    
    # Compute ξ
    log_xi = np.zeros((T-1, N, N))
    
    for t in range(T-1):
        for i in range(N):
            for j in range(N):
                log_xi[t, i, j] = (log_alpha[t, i] + 
                                   log_A[i, j] + 
                                   log_emission[t+1, j] + 
                                   log_beta[t+1, j])
        
        # Normalize: divide by P(O|λ)
        log_xi[t] -= logsumexp(log_xi[t].flatten())
    
    # Convert to normal space
    xi = np.exp(log_xi)
    
    return xi


# ==================== PARAMETER RE-ESTIMATION (3e) ====================

def reestimate_parameters(observations_list, A, means, covs, variance_floor):
    """
    Baum-Welch re-estimation of HMM parameters
    
    Args:
        observations_list: list of (D, T) MFCC arrays
        A: (N, N) current transition matrix
        means: (N, D) current state means
        covs: (N, D) current state variances
        variance_floor: (D,) minimum variance values
    
    Returns:
        A_new: (N, N) updated transition matrix
        means_new: (N, D) updated state means
        covs_new: (N, D) updated state variances
        total_log_likelihood: sum of log P(O|λ) over all utterances
    """
    N, D = means.shape
    
    # Accumulators
    A_num = np.zeros((N, N))
    A_den = np.zeros(N)
    
    means_num = np.zeros((N, D))
    means_den = np.zeros(N)
    
    covs_num = np.zeros((N, D))
    covs_den = np.zeros(N)
    
    total_log_likelihood = 0.0
    
    # Process each training utterance
    for observations in observations_list:
        # Forward-Backward
        log_alpha, log_likelihood = forward_algorithm(observations, A, means, covs)
        log_beta = backward_algorithm(observations, A, means, covs)
        
        total_log_likelihood += log_likelihood
        
        # Compute γ and ξ
        gamma = compute_gamma(log_alpha, log_beta)
        xi = compute_xi(observations, A, means, covs, log_alpha, log_beta)
        
        T = observations.shape[1]
        
        # Accumulate for A
        for i in range(N):
            for j in range(N):
                A_num[i, j] += np.sum(xi[:, i, j])
            A_den[i] += np.sum(gamma[:-1, i])
        
        # Accumulate for means and covs
        for i in range(N):
            # Mean numerator: Σ_t γ(t,i) * o_t
            weighted_obs = observations * gamma[:, i].reshape(1, -1)
            means_num[i] += np.sum(weighted_obs, axis=1)
            means_den[i] += np.sum(gamma[:, i])
            
            # Variance numerator: Σ_t γ(t,i) * (o_t - μ_i)²
            # Note: we'll use the OLD mean for this iteration
            diff = observations - means[i].reshape(-1, 1)
            weighted_sq_diff = (diff ** 2) * gamma[:, i].reshape(1, -1)
            covs_num[i] += np.sum(weighted_sq_diff, axis=1)
            covs_den[i] += np.sum(gamma[:, i])
    
    # Re-estimate A
    A_new = np.zeros((N, N))
    for i in range(N):
        if A_den[i] > 0:
            A_new[i] = A_num[i] / A_den[i]
        else:
            A_new[i] = A[i]  # Keep old values if no data
    
    # Ensure last row is zero (exit state)
    A_new[-1, :] = 0.0
    
    # Ensure rows sum to <= 1
    row_sums = np.sum(A_new, axis=1)
    for i in range(N-1):
        if row_sums[i] > 1.0:
            A_new[i] /= row_sums[i]
    
    # Re-estimate means
    means_new = np.zeros((N, D))
    for i in range(N):
        if means_den[i] > 0:
            means_new[i] = means_num[i] / means_den[i]
        else:
            means_new[i] = means[i]
    
    # Re-estimate variances with floor
    covs_new = np.zeros((N, D))
    for i in range(N):
        if covs_den[i] > 0:
            covs_new[i] = covs_num[i] / covs_den[i]
        else:
            covs_new[i] = covs[i]
        
        # Apply variance floor
        covs_new[i] = np.maximum(covs_new[i], variance_floor)
    
    return A_new, means_new, covs_new, total_log_likelihood


# ==================== VITERBI DECODING ====================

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


# ==================== MAIN TRAINING LOOP ====================

def train_hmm_models():
    """
    Main training function
    """
    print("=" * 70)
    print("TASK 3: HMM TRAINING WITH BAUM-WELCH ALGORITHM")
    print("=" * 70)
    
    # Load initial models
    print(f"\nLoading initial models from: {INIT_MODEL_PATH}")
    init_data = np.load(INIT_MODEL_PATH, allow_pickle=True)
    
    # Extract global parameters
    global_mean = init_data['global_mean']
    global_var = init_data['global_var']
    variance_floor = init_data['variance_floor']
    init_A = init_data['init_A']
    
    print(f"Variance floor: {variance_floor}")
    print(f"Initial A matrix shape: {init_A.shape}")
    
    # Load development MFCCs and organize by word
    print(f"\nLoading MFCC files from: {DEV_MFCC_FOLDER}")
    mfcc_files = sorted(glob(os.path.join(DEV_MFCC_FOLDER, "*_mfcc.csv")))
    print(f"Found {len(mfcc_files)} development files")
    
    # Group files by word label
    word_groups = {}
    for f in mfcc_files:
        label = extract_word_label(f)
        if label is not None:
            if label not in word_groups:
                word_groups[label] = []
            word_groups[label].append(f)
    
    print(f"Organized into {len(word_groups)} word classes")
    
    # Initialize models for each word
    # Check if K-means initialization is available
    word_models = {}
    
    for word_idx in sorted(word_groups.keys()):
        # Try to load K-means initialization, fallback to flat-start
        key_name = f"key_{word_idx}_centroids"
        
        if key_name in init_data:
            print(f"Using K-means initialization for word {word_idx}")
            means = init_data[f"key_{word_idx}_centroids"]
            covs = init_data[f"key_{word_idx}_covs"]
        else:
            print(f"Using flat-start initialization for word {word_idx}")
            means = np.tile(global_mean, (N_STATES, 1))
            covs = np.tile(global_var, (N_STATES, 1))
        
        word_models[word_idx] = {
            'A': init_A.copy(),
            'means': means.copy(),
            'covs': covs.copy(),
            'files': word_groups[word_idx]
        }
    
    # Training iterations
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    
    training_log = []
    
    for iteration in range(1, N_ITERATIONS + 1):
        print(f"\n{'='*70}")
        print(f"ITERATION {iteration}/{N_ITERATIONS}")
        print(f"{'='*70}")
        
        iteration_results = {'iteration': iteration}
        
        # Train each word model
        for word_idx in tqdm(sorted(word_models.keys()), desc=f"Training words (iter {iteration})"):
            model = word_models[word_idx]
            
            # Load observations for this word
            observations_list = []
            for f in model['files']:
                obs = load_mfcc_file(f)
                observations_list.append(obs)
            
            # Re-estimate parameters
            A_new, means_new, covs_new, log_likelihood = reestimate_parameters(
                observations_list,
                model['A'],
                model['means'],
                model['covs'],
                variance_floor
            )
            
            # Update model
            model['A'] = A_new
            model['means'] = means_new
            model['covs'] = covs_new
            
            # Store log likelihood
            avg_log_likelihood = log_likelihood / len(observations_list)
            iteration_results[f'word_{word_idx}_loglik'] = avg_log_likelihood
            
            print(f"  Word {word_idx:2d}: avg log-likelihood = {avg_log_likelihood:12.4f}")
        
        training_log.append(iteration_results)
        
        # Save models after this iteration
        save_path = os.path.join(OUTPUT_DIR, f"models_iter_{iteration:02d}.npz")
        save_dict = {
            'iteration': iteration,
            'variance_floor': variance_floor,
            'global_mean': global_mean,
            'global_var': global_var
        }
        
        for word_idx, model in word_models.items():
            save_dict[f'word_{word_idx}_A'] = model['A']
            save_dict[f'word_{word_idx}_means'] = model['means']
            save_dict[f'word_{word_idx}_covs'] = model['covs']
        
        np.savez(save_path, **save_dict)
        print(f"\nSaved models to: {save_path}")
    
    # Save training log
    log_csv_path = os.path.join(RESULTS_DIR, "training_log.csv")
    with open(log_csv_path, 'w', newline='') as f:
        if training_log:
            writer = csv.DictWriter(f, fieldnames=training_log[0].keys())
            writer.writeheader()
            writer.writerows(training_log)
    
    print(f"\nTraining log saved to: {log_csv_path}")
    
    # Plot training curves
    plot_training_curves(training_log)
    
    return word_models


def plot_training_curves(training_log):
    """
    Plot training log likelihood curves
    """
    iterations = [r['iteration'] for r in training_log]
    
    # Get all word indices
    word_indices = set()
    for r in training_log:
        for k in r.keys():
            if k.startswith('word_') and k.endswith('_loglik'):
                word_idx = int(k.split('_')[1])
                word_indices.add(word_idx)
    
    word_indices = sorted(word_indices)
    
    plt.figure(figsize=(12, 6))
    
    for word_idx in word_indices:
        key = f'word_{word_idx}_loglik'
        logliks = [r[key] for r in training_log]
        plt.plot(iterations, logliks, marker='o', label=f'Word {word_idx}')
    
    plt.xlabel('Iteration')
    plt.ylabel('Average Log-Likelihood')
    plt.title('Training Curves: Log-Likelihood vs Iteration')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(RESULTS_DIR, 'training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to: {save_path}")
    plt.close()


# ==================== EVALUATION ====================

def evaluate_model(model_path, eval_folder):
    """
    Evaluate trained models on development or evaluation set
    """
    print("\n" + "=" * 70)
    print("EVALUATING MODEL")
    print("=" * 70)
    
    # Load trained models
    print(f"Loading models from: {model_path}")
    model_data = np.load(model_path, allow_pickle=True)
    
    # Extract models
    word_models = {}
    word_indices = set()
    
    for key in model_data.files:
        if key.startswith('word_') and key.endswith('_A'):
            word_idx = int(key.split('_')[1])
            word_indices.add(word_idx)
    
    for word_idx in sorted(word_indices):
        word_models[word_idx] = {
            'A': model_data[f'word_{word_idx}_A'],
            'means': model_data[f'word_{word_idx}_means'],
            'covs': model_data[f'word_{word_idx}_covs']
        }
    
    print(f"Loaded {len(word_models)} word models")
    
    # Load test files
    test_files = sorted(glob(os.path.join(eval_folder, "*_mfcc.csv")))
    print(f"Found {len(test_files)} test files")
    
    # Evaluate
    true_labels = []
    predicted_labels = []
    
    for test_file in tqdm(test_files, desc="Evaluating"):
        # Get true label
        true_label = extract_word_label(test_file)
        if true_label is None:
            continue
        
        # Load observations
        observations = load_mfcc_file(test_file)
        
        # Compute likelihood for each model
        best_score = -np.inf
        best_word = None
        
        for word_idx, model in word_models.items():
            log_prob, _ = viterbi_decode(
                observations,
                model['A'],
                model['means'],
                model['covs']
            )
            
            if log_prob > best_score:
                best_score = log_prob
                best_word = word_idx
        
        true_labels.append(true_label)
        predicted_labels.append(best_word)
    
    # Compute accuracy
    correct = sum(t == p for t, p in zip(true_labels, predicted_labels))
    accuracy = correct / len(true_labels) * 100
    
    print(f"\nAccuracy: {accuracy:.2f}% ({correct}/{len(true_labels)})")
    
    # Confusion matrix
    plot_confusion_matrix(true_labels, predicted_labels, list(word_models.keys()))
    
    return accuracy, true_labels, predicted_labels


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


# ==================== MAIN ====================

if __name__ == "__main__":
    # Train models
    trained_models = train_hmm_models()
    
    # Evaluate on development set
    final_model_path = os.path.join(OUTPUT_DIR, f"models_iter_{N_ITERATIONS:02d}.npz")
    
    print("\n" + "=" * 70)
    print("DEVELOPMENT SET EVALUATION")
    dev_accuracy, _, _ = evaluate_model(final_model_path, DEV_MFCC_FOLDER)
    
    print("\n" + "=" * 70)
    print("EVALUATION SET EVALUATION")
    eval_accuracy, _, _ = evaluate_model(final_model_path, EVAL_MFCC_FOLDER)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print(f"Final Development Accuracy: {dev_accuracy:.2f}%")
    print(f"Final Evaluation Accuracy: {eval_accuracy:.2f}%")
    print("=" * 70)