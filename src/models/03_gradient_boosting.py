"""
Model 3: Gradient Boosting Regressor
Run standalone: python 03_gradient_boosting.py
"""
from sklearn.ensemble import GradientBoostingRegressor
from common import load_split, evaluate

if __name__ == "__main__":
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = load_split()

    model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                       max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    evaluate("Gradient Boosting", y_test, y_pred, noisy_test)
