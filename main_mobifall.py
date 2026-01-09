from src.mobifall_old.dataset_loader_mobifall import load_mobifall
from src.mobifall_old.train_mobifall_model import train_mobifall_model

MOBIFALL_BASE = "data/mobifall"

X, y = load_mobifall(MOBIFALL_BASE)
train_mobifall_model(X, y)