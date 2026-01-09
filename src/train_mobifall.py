from dataset_loader_mobifall import load_mobifall
from train_fall_model import train_fall_detector

def main():
    base_path = "data/MobiFall_Dataset_v2.0"

    X, y = load_mobifall(base_path)

    print("MobiFall samples:", X.shape)

    train_fall_detector(X, y)

if __name__ == "__main__":
    main()
