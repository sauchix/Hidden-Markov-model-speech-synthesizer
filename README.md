# Speech-Recognition-Group-project


# PDF link to project report:

[Hidden Markov Model Speech Classifier (PDF)](Hidden%20Markov%20Model%20Speech%20Classifier.pdf)


# README:

This project presents the design and implementation of a speech recogniser by training a Hidden
Markov Model (HMM). This assignment focuses on 11 different words in English.
The project is split into a 5-part workflow:
1) Extracting 13-dimensional Mel-frequency Cepstral Coefficients (MFCC) from all the words
in the given development and evaluation set.
2) Initialising a set of Prototype HMMs for each word by calculating global mean and variance
statistics of the MFCC features from the development and evaluation set
3) Training the HMMs with the training data using the Baum-Welch equation.
4) Evaluating of the trained HMMs using the Viterbi algorithm as a decoder on the development
set of words
5) Evaluating the performance of the recognisers on the evaluation set as well as other recorded
data from the group.
The report will outline the methodologies applied to each stage of the workflow and outlines the
results obtained from the evaluation and development data sets. These results provide the insights into
HMMs and highlight the strengths and weaknesses of HMM-based speech recognition, as well as the
factors influencing overall system performance.
