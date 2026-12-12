"""
Model 1: Linear Regression
Run standalone: python 01_linear_regression.py
"""
from sklearn.linear_model import LinearRegression
from common import load_split, evaluate

if __name__ == "__main__":
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = load_split()

    model = LinearRegression()
    model.fit(X_train_s, y_train)          # scaled features
    y_pred = model.predict(X_test_s)

    evaluate("Linear Regression", y_test, y_pred, noisy_test)
