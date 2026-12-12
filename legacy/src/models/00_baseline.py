"""
Baseline: the unmitigated noisy expectation value, with NO ML correction.
Run this first -- every other model script compares its improvement against
this number.
"""
from common import load_split, evaluate

if __name__ == "__main__":
    _, _, _, _, y_train, y_test, noisy_test = load_split()
    evaluate("Unmitigated Baseline", y_test, noisy_test, noisy_test)
