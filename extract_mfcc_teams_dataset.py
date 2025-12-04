import os
import librosa
import numpy as np

INPUT_FOLDER = "teams_dataset"
OUTPUT_FOLDER = "mfcc-coeffs-recorded"

SR = 16000        # sample rate
N_MFCC = 13       # must match your other MFCCs

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def process_file(path):
    print(f"Processing {path}...")
    # load audio (librosa handles m4a/mp3/wav if ffmpeg is available)
    y, sr = librosa.load(path, sr=SR)

    # compute MFCCs -> shape (n_mfcc, T)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)

    # build output filename: keep base name and add _mfcc.csv
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    out_path = os.path.join(OUTPUT_FOLDER, name + "_mfcc.csv")

    np.savetxt(out_path, mfcc, delimiter=",")
    print(f"Saved MFCCs to {out_path}")

def main():
    audio_exts = (".m4a", ".wav", ".mp3")
    files = [f for f in os.listdir(INPUT_FOLDER)
             if f.lower().endswith(audio_exts)]

    if not files:
        print("No audio files found in", INPUT_FOLDER)
        return

    for fname in files:
        fpath = os.path.join(INPUT_FOLDER, fname)
        process_file(fpath)

    print("Done extracting MFCCs for team dataset.")

if __name__ == "__main__":
    main()
