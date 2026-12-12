"""
Model 6: Support Vector Regression (SVR, RBF kernel)
Run standalone: python 06_svr.py
"""
from sklearn.svm import SVR
from common import load_split, evaluate

if __name__ == "__main__":
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = load_split()

    model = SVR(kernel="rbf", C=10, epsilon=0.05)
    model.fit(X_train_s, y_train)           # SVR needs scaled features
    y_pred = model.predict(X_test_s)

    evaluate("SVR (RBF kernel)", y_test, y_pred, noisy_test)
