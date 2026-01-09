import os
import numpy as np

def load_har_subjectwise_v2(base_path):
    X_train = np.loadtxt(os.path.join(base_path, "train/X_train.txt"))
    y_train = np.loadtxt(os.path.join(base_path, "train/y_train.txt")).astype(int)
    subj_train = np.loadtxt(os.path.join(base_path, "train/subject_train.txt"))

    X_test = np.loadtxt(os.path.join(base_path, "test/X_test.txt"))
    y_test = np.loadtxt(os.path.join(base_path, "test/y_test.txt")).astype(int)
    subj_test = np.loadtxt(os.path.join(base_path, "test/subject_test.txt"))

    # Train: subjects 1–20, Test: 21–30
    Xtr = X_train[subj_train <= 20]
    ytr = y_train[subj_train <= 20]

    Xte = X_test[subj_test > 20]
    yte = y_test[subj_test > 20]

    return Xtr, ytr, Xte, yte
