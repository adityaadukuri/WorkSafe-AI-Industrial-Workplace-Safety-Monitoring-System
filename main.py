from src.dataset_loader_uci import load_uci_har
from src.train_activity_model import train_activity_classifier

def main():
    base_path = "data/human_activity_recognition_using_smartphones/UCI HAR Dataset"

    X_train, y_train = load_uci_har(base_path, split="train")
    X_test, y_test = load_uci_har(base_path, split="test")

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    train_activity_classifier(
        X_train, y_train,
        X_test, y_test
    )

if __name__ == "__main__":
    main()
