import numpy as np


def load_fusion_dataset():
    X, y, expert_id = [], [], []

    # ===== HAR =====
    har_X = np.load("embeddings_output/har_embeddings.npy")
    har_y = np.load("embeddings_output/har_labels.npy")

    X.append(har_X)
    y.append(har_y)
    expert_id.append(np.zeros(len(har_X), dtype=int))

    # ===== WISDM2 =====
    wisdm_X = np.load("embeddings_output/wisdm2_embeddings.npy")
    wisdm_y = np.load("embeddings_output/wisdm2_labels.npy")

    X.append(wisdm_X)
    y.append(wisdm_y)
    expert_id.append(np.ones(len(wisdm_X), dtype=int))

    X = np.concatenate(X, axis=0)
    y = np.concatenate(y, axis=0)
    expert_id = np.concatenate(expert_id, axis=0)

    return X, y, expert_id
