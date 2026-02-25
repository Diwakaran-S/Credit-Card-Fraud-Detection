import os
import warnings


warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4" 

from src.data_loader import load_data, split_features_target
from src.preprocessing import preprocess_data
from src.imbalance_handler import apply_smote
from src.train import train_model
from src.evaluate import evaluate_model
from src.utils import save_model


def main():

    print("\n Starting Credit Card Fraud Detection Pipeline...\n")
    df = load_data("data/creditcard.csv")

   
    X, y = split_features_target(df)

    print("\n Original Class Distribution:")
    print(y.value_counts())

   
    X_train, X_test, y_train, y_test = preprocess_data(X, y)

   
    X_resampled, y_resampled = apply_smote(X_train, y_train)

    print("\n Training Model...")
    model = train_model(X_resampled, y_resampled)

    print("\n Evaluating Model...")
    evaluate_model(model, X_test, y_test)

   
    save_model(model)

    print("\n Pipeline Completed Successfully!\n")


if __name__ == "__main__":
    main()