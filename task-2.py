# %%

import numpy as np
import os
import pickle  
from glob import glob

mfcc_folder = 'mfcc-coeffs-development'
model_saved_path = 'model_initialised.pkl'

mfcc_csv = glob(f'{mfcc_folder}/*.csv')

print(f'Loading {len(mfcc_csv)} csv files')

# 1. Computing global stats

all_features = []
total_frames = 0

for f in mfcc_csv:
    data = np.loadtxt(f, delimiter=',')     # 13 rows, N columns
    data = data.T       # Transpose it because numpy uses rows = samples, cols = 13 features

    all_features.append(data)
    total_frames += data.shape[0]   # Total frames of all the audio files

global_matrix = np.vstack(all_features)     # Stacking everything into one global matrix

# 2. Calculating the initialisation stats, global mean and global variance (Flat start)
global_mean = np.mean(global_matrix, axis = 0)
global_var = np.var(global_matrix, axis = 0)
print(f"Global mean = {global_mean}")
print(f"Global variance = {global_var}")

# 3. Calculating the self-loop transition probability alpha from the average duration tau
num_files = len(mfcc_csv)
num_states = 8      # Since we are doing 8-state HMM model
avg_frames_per_word = total_frames / num_files

tau = avg_frames_per_word / num_states  # Average frames per state tau

# Formula for self-loop transition probability: aii = exp(-1 / (t - 1)).
aii = np.exp(-1 / (tau - 1))    # Probability of staying in the same state
aij = 1.0 - aii     # Probability of moving to next state

print(f"Average frames per word: {avg_frames_per_word:.3f}")
print(f"Tau - Frames per state: {tau:.4f}")
print(f"Self-loop probability (aii): {aii:.4f}")
print(f"Next-state probability (aij): {aij:.4f}")

# 4. Building 8x8 Transition Matrix (Strictly left to right). Row i Col i = Self loop, Row i, Col i+1 = Next state
A_matrix = np.zeros((num_states, num_states))   # Starting with all zeros so illegal moves are 0% prob
for i in range(num_states):
    A_matrix[i,i] = aii         # Staying in state i is aii probability
    if i < num_states - 1:
        A_matrix[i, i+1] = aij      # Moving from state i to i+1 is aij probability

A_matrix[num_states-1, num_states-1] = 1.0      # This is the last state so 100% probability to stay

# 5. Building the initial HMM models
words = ["heed", "hid", "head", "had", "hard", "hud", "hod", "hoard", "hood", "who'd", "heard"]
models = {}

for word in words:
    models[word] = {
        'name': word,
        "means": np.tile(global_mean, (num_states, 1)),
        "vars": np.tile(global_var, (num_states, 1)),
        "trans": A_matrix.copy()        # 8x8 transition matrix
    }

with open(model_saved_path, 'wb') as f:
    pickle.dump(models, f)

print(f"Saved 11 initialized models to {model_saved_path}")
