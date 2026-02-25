import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    print("Dataset Loaded Successfully")
    print("Shape:", df.shape)
    return df

def split_features_target(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]
    return X, y