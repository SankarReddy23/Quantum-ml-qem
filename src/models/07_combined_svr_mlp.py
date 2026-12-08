"""
Model 7: COMBINED MODEL (as requested by lecturer)
Combines two individually-trained models into one predictor. Two standard
ways to do this are shown -- pick whichever your lecturer meant, or report
both:

  (A) Averaging ensemble: simply average the two models' predictions.
      Simple, easy to explain, often a solid improvement for free.

  (B) Stacking ensemble: train a small "meta-model" (Linear Regression)
      whose job is to learn the best way to combine the two base models'
      predictions, rather than just averaging them equally. This is the
      more common formal meaning of "combine two models" / "ensemble
      learning" in an ML course.

Uses SVR + MLP here since they were the two best-performing individual
models in this project. Swap in any two of the other model files' estimators
if your lecturer wants a different pair combined.

Run standalone: python 07_combined_svr_mlp.py
"""
import numpy as np
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import StackingRegressor
from common import load_split, evaluate

if __name__ == "__main__":
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = load_split()

    # --- Train the two base models individually first ---
    svr = SVR(kernel="rbf", C=10, epsilon=0.05)
    svr.fit(X_train_s, y_train)
    svr_pred = svr.predict(X_test_s)

    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                        max_iter=3000, early_stopping=True, random_state=42)
    mlp.fit(X_train_s, y_train)
    mlp_pred = mlp.predict(X_test_s)

    # ---------------------------------------------------------------
    # (A) Averaging ensemble
    # ---------------------------------------------------------------
    avg_pred = (svr_pred + mlp_pred) / 2
    evaluate("Combined: SVR+MLP (Average Ensemble)", y_test, avg_pred, noisy_test)

    # ---------------------------------------------------------------
    # (B) Stacking ensemble (meta-model learns the combination weights)
    # ---------------------------------------------------------------
    stack = StackingRegressor(
        estimators=[
            ("svr", SVR(kernel="rbf", C=10, epsilon=0.05)),
            ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                  max_iter=3000, early_stopping=True, random_state=42)),
        ],
        final_estimator=LinearRegression(),
        cv=5,
    )
    stack.fit(X_train_s, y_train)
    stack_pred = stack.predict(X_test_s)
    evaluate("Combined: SVR+MLP (Stacking Ensemble)", y_test, stack_pred, noisy_test)

    print("\n--- Individual base model scores for reference ---")
    evaluate("  (base) SVR alone", y_test, svr_pred, noisy_test, save=False)
    evaluate("  (base) MLP alone", y_test, mlp_pred, noisy_test, save=False)
