"""
Model 4: HistGradientBoosting Regressor (sklearn's built-in LightGBM-style booster)
Run standalone: python 04_histgradientboosting.py
"""
from sklearn.ensemble import HistGradientBoostingRegressor
from common import load_split, evaluate

if __name__ == "__main__":
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = load_split()

    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    evaluate("HistGradientBoosting (LightGBM-style)", y_test, y_pred, noisy_test)
