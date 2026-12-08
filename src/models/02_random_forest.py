"""
Model 2: Random Forest Regressor
Run standalone: python 02_random_forest.py
"""
from sklearn.ensemble import RandomForestRegressor
from common import load_split, evaluate

if __name__ == "__main__":
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = load_split()

    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)             # tree models don't need scaling
    y_pred = model.predict(X_test)

    evaluate("Random Forest", y_test, y_pred, noisy_test)
