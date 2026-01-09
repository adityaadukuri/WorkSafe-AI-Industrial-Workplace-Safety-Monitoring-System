import arff
import numpy as np
import os


def load_arff_features(path):
    """
    Loads a single ARFF feature file.
    Returns:
      X -> (N, F) feature matrix
      y -> (N,) labels
    """
    with open(path, "r") as f:
        dataset = arff.load(f)

    data = dataset["data"]
    attributes = dataset["attributes"]

    feature_indices = []
    label_index = None

    for i, (name, attr_type) in enumerate(attributes):
        lname = name.lower()
        if attr_type in ["NUMERIC", "REAL"] and lname not in [
            "user",
            "subject",
            "timestamp",
            "time",
        ]:
            feature_indices.append(i)
        elif lname in ["activity", "class", "label"]:
            label_index = i

    if label_index is None:
        raise ValueError(f"No label column found in {path}")

    X, y = [], []

    for row in data:
        X.append([float(row[i]) for i in feature_indices])
        y.append(row[label_index])

    return np.array(X), np.array(y)


def load_wisdm2_feature_dataset(base_path):
    """
    Loads ALL WISDM2 feature ARFF files (phone + watch).
    """
    X_all, y_all = [], []

    for device in ["phone", "watch"]:
        for sensor in ["accel", "gyro"]:
            folder = os.path.join(base_path, device, sensor)

            for file in sorted(os.listdir(folder)):
                if file.endswith(".arff"):
                    X, y = load_arff_features(os.path.join(folder, file))
                    X_all.append(X)
                    y_all.append(y)

    return np.concatenate(X_all), np.concatenate(y_all)
