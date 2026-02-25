import joblib
import os

def save_model(model, path="models/fraud_model.pkl"):

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, path)

    print("Model Saved at:", path)