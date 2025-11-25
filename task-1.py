# %%

import librosa # computing mfcc
import numpy as np
import matplotlib.pyplot as plt #plotting mfcc curve
import os #saving mfcc files to a txt file
from glob import glob #to select and read all mp3 files

# filepaths to dev and eval files (change filepath if needed!)
development_files = glob('development-set/*.mp3')
evaluation_files = glob('evaluation-set/*.mp3')

#filepaths to save all mfcc (change filepath if needed!)
dev_save_path = 'mfcc-coeffs-development'
eval_save_path = 'mfcc-coeffs-evaluation'



#loading audio files from development folder
print('\n Development File Coefficients')
for file in development_files:
    #loading in file
    y, sr = librosa.load(file)
    print(file)
    print('\n')
    
    n_window = int(0.03 *sr) # librosa does not understand seconds so we conver to samples
    n_hop = int(0.01*sr)

    #calculation of MFCC coefficients (Number of coeffs = 13)
    dev_mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, win_length=n_window, hop_length=n_hop, window='hamming')
    print(dev_mfcc)

    # saving the coefficients to a .csv file 
    base = os.path.basename(file).replace(".mp3", "_mfcc.csv")
    output_file = os.path.join(dev_save_path, base)

    np.savetxt(output_file, dev_mfcc, delimiter=',')
    print(f"Saved Development MFCC coefficient to {output_file}")
  

print('\n Evaluation File Coefficients')
for file in evaluation_files:
    z, sr = librosa.load(file)
    print(file)
    print('\n')

    n_window = int(0.03 *sr) # librosa does not understand seconds so we conver to samples
    n_hop = int(0.01*sr)

    eval_mfcc = librosa.feature.mfcc(y=z, sr=sr,n_mfcc=13, win_length=n_window, hop_length=n_hop, window='hamming')
    print(eval_mfcc)

    # saving the coefficients to a .csv file 
    base = os.path.basename(file).replace(".mp3", "_mfcc.csv")
    output_file = os.path.join(eval_save_path, base)

    np.savetxt(output_file, eval_mfcc, delimiter=',')
    print(f"Saved Evaluation MFCC coefficient to {output_file}")






