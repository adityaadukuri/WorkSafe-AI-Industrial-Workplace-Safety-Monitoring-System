#training
from src.har_old.dataset_loader_har_features import load_har
from src.har_old.train_har_model_features import train_har_model

HAR_BASE = "data/har/dataset"

X_train, y_train = load_har(HAR_BASE, split="train")
train_har_model(X_train, y_train)
