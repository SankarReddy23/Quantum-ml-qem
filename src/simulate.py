"""Run from the repository root. Each circuit uses independent shot streams."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error

from recover import d

graphs = pd.read_csv("data/processed/qaoa_graphs_v2.csv").set_index("graph_id")
backend = AerSimulator(method="density_matrix", max_parallel_threads=1)


def simulate(row, angles):
    n = row.n_qubits
    edges = json.loads(graphs.loc[row.graph_id, "edges_json"])
    assert n == graphs.loc[row.graph_id, "n_qubits"] and len(edges) == row.n_edges
    states = np.arange(2**n)
    cost = sum(((states >> i) ^ (states >> j)) & 1 for i, j in edges)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for gamma, beta in zip(*angles):
        for i, j in edges:
            qc.cx(i, j)
            qc.rz(2 * gamma, j)
            qc.cx(i, j)
        qc.rx(2 * beta, range(n))
    ideal = float(Statevector.from_instruction(qc).probabilities() @ cost)
    assert abs(ideal - row.ideal_expectation) < 1e-10, (
        row.circuit_id,
        ideal,
        row.ideal_expectation,
    )
    out = dict(
        circuit_id=row.circuit_id,
        graph_id=row.graph_id,
        n_qubits=n,
        n_edges=len(edges),
        p=row.p_qaoa_depth,
        gammas=json.dumps(angles[0]),
        betas=json.dumps(angles[1]),
        depth=qc.depth(),
        cx_depth=qc.depth(lambda op: op.operation.name == "cx"),
        **{"n_" + gate: int(count) for gate, count in qc.count_ops().items()},
        one_q=row.sx_error,
        two_q=row.cx_error,
        readout=row.readout_error,
        profile=row.device_profile,
        ideal=ideal,
    )
    # Apply independent classical bit flips as X errors just before Z sampling.
    qc.id(range(n))
    qc.save_probabilities()
    raw = {}
    for scale in (1, 2, 3):
        model = NoiseModel()
        model.add_all_qubit_quantum_error(
            depolarizing_error(scale * row.sx_error, 1), ["h", "rx"]
        )
        model.add_all_qubit_quantum_error(
            depolarizing_error(scale * row.cx_error, 2), ["cx"]
        )
        r = scale * row.readout_error
        model.add_all_qubit_quantum_error(pauli_error([("X", r), ("I", 1 - r)]), ["id"])
        res = backend.run(qc, noise_model=model, shots=1, seed_simulator=42).result()
        prob = np.asarray(res.data(0)["probabilities"])
        assert np.isclose(prob.sum(), 1) and prob.min() > -1e-10
        prob = np.maximum(prob, 0)
        rng = np.random.default_rng([42, row.circuit_id, scale])
        counts = rng.multinomial(2048, prob / prob.sum())
        raw[str(scale)] = counts.tolist()
        out[f"scale{scale}"] = counts @ cost / 2048
        out[f"mean{scale}"] = prob @ cost
        if scale == 1:
            extra = rng.multinomial(4096, prob / prob.sum())
            raw["extra"] = extra.tolist()
            out["budget6144"] = (counts + extra) @ cost / 6144
    out["zne"] = (4 * out["scale1"] + out["scale2"] - 2 * out["scale3"]) / 3
    return out, raw


if __name__ == "__main__":
    angles = json.loads(Path("data/aer/angles.json").read_text())
    assert len(angles) == len(d) == 1500
    rows = []
    import gzip

    with gzip.open("data/aer/counts.jsonl.gz", "wt") as f:
        for row, ab in zip(d.itertuples(), angles):
            result, raw = simulate(row, ab)
            rows.append(result)
            f.write(json.dumps({"id": row.circuit_id, "counts": raw}) + "\n")
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv("data/aer/circuits.csv", index=False)
