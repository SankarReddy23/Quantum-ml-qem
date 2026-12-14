"""Verify Eq. (4) against Aer for a normalized state on one and two qubits."""

import numpy as np
from qiskit.quantum_info import DensityMatrix, random_density_matrix
from qiskit_aer.noise import depolarizing_error

for k, base in [(1, 0.0012), (2, 0.035)]:
    state = random_density_matrix(2**k, seed=42)
    for scale in (1, 2, 3):
        strength = scale * base
        channel = depolarizing_error(strength, k)
        actual = DensityMatrix(state).evolve(channel.to_quantumchannel()).data
        expected = (1 - strength) * state.data + strength * np.eye(2**k) / (2**k)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        print(k, scale, np.max(abs(actual - expected)))
