"""
Model 5: MLP (Multi-Layer Perceptron / Neural Network)
Run standalone: python 05_mlp.py
"""
from sklearn.neural_network import MLPRegressor
from common import load_split, evaluate

if __name__ == "__main__":
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = load_split()

    model = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                          max_iter=3000, early_stopping=True, random_state=42)
    model.fit(X_train_s, y_train)           # neural nets need scaled features
    y_pred = model.predict(X_test_s)

    evaluate("MLP (Neural Net)", y_test, y_pred, noisy_test)
