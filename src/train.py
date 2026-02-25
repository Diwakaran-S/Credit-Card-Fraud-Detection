from sklearn.linear_model import LogisticRegression

def train_model(X_train, y_train):

    model = LogisticRegression(
        solver="liblinear",   
        max_iter=500         
    )

    model.fit(X_train, y_train)

    print(" Model Training Completed")

    return model