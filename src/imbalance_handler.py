from imblearn.over_sampling import SMOTE

def apply_smote(X_train, y_train):

    print("\n⚖ Applying SMOTE...")

    smote = SMOTE(
        random_state=42,
        sampling_strategy=0.5   
    )

    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print("After SMOTE:")
    print(y_resampled.value_counts())

    return X_resampled, y_resampled