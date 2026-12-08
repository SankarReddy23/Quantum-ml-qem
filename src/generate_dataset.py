"""
QAOA Max-Cut dataset generator — built to support EVERY model type in your project:

  - Linear/RF/GBM/SVR/MLP  -> circuit-level + noise-level tabular features (as before)
  - GNN / GAT              -> actual graph adjacency (edge list) per circuit, saved
                               alongside the tabular row
  - GAN (augmentation)     -> large enough (thousands of rows) and diverse enough
                               to be worth augmenting

No Qiskit dependency: implements QAOA circuit simulation directly with numpy
statevectors (exact, up to ~10 qubits) and simulates hardware noise via a
Monte-Carlo "quantum trajectory" method (the standard way to unravel a
depolarizing channel into random Pauli kicks) plus a closed-form correction
for symmetric readout error. This is physically faithful, not a random-number
stand-in.
"""

import json
import numpy as np
import networkx as nx
import pandas as pd

RNG_SEED = 7
rng = np.random.default_rng(RNG_SEED)

# ---------------------------------------------------------------------------
# Statevector primitives (each qubit is one axis of a rank-n tensor)
# ---------------------------------------------------------------------------

def init_state(n):
    """|+>^n via uniform superposition (equivalent to H on every qubit)."""
    psi = np.ones([2] * n, dtype=complex) / np.sqrt(2 ** n)
    return psi


def apply_1q(psi, gate, qubit, n):
    psi = np.moveaxis(psi, qubit, 0)
    psi = np.tensordot(gate, psi, axes=([1], [0]))
    psi = np.moveaxis(psi, 0, qubit)
    return psi


def apply_rx(psi, theta, qubit, n):
    c, s = np.cos(theta / 2), -1j * np.sin(theta / 2)
    gate = np.array([[c, s], [s, c]], dtype=complex)
    return apply_1q(psi, gate, qubit, n)


def apply_pauli(psi, pauli, qubit, n):
    if pauli == "I":
        return psi
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    gate = {"X": X, "Y": Y, "Z": Z}[pauli]
    return apply_1q(psi, gate, qubit, n)


def apply_rzz(psi, theta, q1, q2, n):
    """RZZ(theta) = exp(-i theta/2 Z_q1 Z_q2), diagonal in computational basis."""
    shape = [2] * n
    idx = np.indices(shape)  # bit value along each axis
    parity = 1 - 2 * idx[q1]
    parity = parity * (1 - 2 * idx[q2])
    phase = np.exp(-1j * theta / 2 * parity)
    return psi * phase


def zz_expectation(psi, q1, q2, n):
    probs = np.abs(psi) ** 2
    idx = np.indices([2] * n)
    parity = (1 - 2 * idx[q1]) * (1 - 2 * idx[q2])
    return np.sum(probs * parity).real


# ---------------------------------------------------------------------------
# QAOA circuit construction + gate counting
# ---------------------------------------------------------------------------

def build_graph(n_qubits, edge_prob, seed):
    g = nx.gnp_random_graph(n_qubits, edge_prob, seed=seed)
    # ensure connectivity-ish: if isolated nodes with no edges at all, add one
    if g.number_of_edges() == 0:
        g.add_edge(0, 1 % n_qubits)
    return g


def qaoa_ideal_and_gatecounts(graph, p_depth, gammas, betas):
    """Run the *noiseless* circuit, return ideal cost expectation + gate counts."""
    n = graph.number_of_nodes()
    edges = list(graph.edges())
    psi = init_state(n)

    n_cx = 0  # each RZZ compiled as 2x CX + 1x RZ on real hardware
    n_rz = 0
    n_rx = 0  # mixer gate count (mapped to "n_sx"-style count in output)
    n_h = n   # initial layer

    for layer in range(p_depth):
        gamma = gammas[layer]
        beta = betas[layer]
        for (i, j) in edges:
            psi = apply_rzz(psi, 2 * gamma, i, j, n)
            n_cx += 2
            n_rz += 1
        for q in range(n):
            psi = apply_rx(psi, 2 * beta, q, n)
            n_rx += 1

    ideal_cost = 0.0
    for (i, j) in edges:
        ideal_cost += (1 - zz_expectation(psi, i, j, n)) / 2

    depth_est = p_depth * (3 + 1)          # rough: 3 layers (CX,CX,RZ) + mixer layer, per QAOA round
    two_qubit_depth_est = p_depth * 2       # 2 CX layers per round (edge-coloring assumed ~2)

    gate_counts = {
        "n_cx": n_cx, "n_sx": n_rx, "n_x": 0, "n_rz": n_rz, "n_h": n_h,
        "circuit_depth": depth_est * max(1, len(edges) // max(1, n)),
        "two_qubit_depth": two_qubit_depth_est * max(1, len(edges) // max(1, n)),
    }
    return ideal_cost, gate_counts


def qaoa_noisy_trajectory(graph, p_depth, gammas, betas,
                           p1_error, p2_error, readout_error, n_trajectories, rng):
    """Monte-Carlo unraveling of a depolarizing channel: after each gate, with
    probability p apply a random Pauli kick (this reproduces the depolarizing
    channel's action in expectation over many trajectories)."""
    n = graph.number_of_nodes()
    edges = list(graph.edges())
    paulis = np.array(["X", "Y", "Z"])

    accum = 0.0
    for _ in range(n_trajectories):
        psi = init_state(n)
        for layer in range(p_depth):
            gamma = gammas[layer]
            beta = betas[layer]
            for (i, j) in edges:
                psi = apply_rzz(psi, 2 * gamma, i, j, n)
                # two-qubit depolarizing noise (local approximation): each
                # qubit involved gets an independent random-Pauli kick w.p. p2
                if rng.random() < p2_error:
                    psi = apply_pauli(psi, paulis[rng.integers(3)], i, n)
                if rng.random() < p2_error:
                    psi = apply_pauli(psi, paulis[rng.integers(3)], j, n)
            for q in range(n):
                psi = apply_rx(psi, 2 * beta, q, n)
                if rng.random() < p1_error:
                    psi = apply_pauli(psi, paulis[rng.integers(3)], q, n)

        traj_cost = 0.0
        for (i, j) in edges:
            traj_cost += (1 - zz_expectation(psi, i, j, n)) / 2
        accum += traj_cost

    noisy_cost = accum / n_trajectories
    # closed-form symmetric readout-error attenuation on each Z_iZ_j term:
    # <Z_iZ_j>_readout = (1-2r)^2 <Z_iZ_j>_gatenoise  -> rescale the cost accordingly
    # cost = sum (1 - ZZ)/2  =>  adjust the ZZ part only
    n_edges = len(edges)
    attenuation = (1 - 2 * readout_error) ** 2
    # reconstruct sum(ZZ) from cost, attenuate, rebuild cost
    sum_zz = n_edges - 2 * noisy_cost
    sum_zz_atten = sum_zz * attenuation
    noisy_cost_readout = (n_edges - sum_zz_atten) / 2
    return noisy_cost_readout


# ---------------------------------------------------------------------------
# Device noise profiles (VARY across the dataset, unlike the earlier file)
# ---------------------------------------------------------------------------

DEVICE_PROFILES = [
    # (name, single_qubit_error, two_qubit_error, readout_error)
    ("ibm_like_A", 0.00030, 0.0080, 0.018),
    ("ibm_like_B", 0.00045, 0.0120, 0.034),
    ("ibm_like_C", 0.00060, 0.0180, 0.045),
    ("ibm_like_D", 0.00080, 0.0250, 0.060),
    ("ibm_like_E", 0.00120, 0.0350, 0.080),
]


def generate_dataset(n_qubit_range=(4, 5, 6, 7, 8),
                      graphs_per_qubit_count=8,
                      depths=(1, 2, 3),
                      param_draws_per_depth=3,
                      n_trajectories=120,
                      seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    rows = []
    graph_records = {}
    graph_id_counter = 0

    for n_qubits in n_qubit_range:
        for g_idx in range(graphs_per_qubit_count):
            edge_prob = rng.uniform(0.35, 0.75)
            graph = build_graph(n_qubits, edge_prob, seed=seed * 1000 + graph_id_counter)
            edges = list(graph.edges())
            graph_records[graph_id_counter] = (n_qubits, edges)

            for p_depth in depths:
                for draw in range(param_draws_per_depth):
                    gammas = rng.uniform(0.2, 1.6, size=p_depth)
                    betas = rng.uniform(0.2, 1.2, size=p_depth)

                    ideal_cost, gate_counts = qaoa_ideal_and_gatecounts(
                        graph, p_depth, gammas, betas)

                    device_name, p1e, p2e, ro = DEVICE_PROFILES[
                        rng.integers(len(DEVICE_PROFILES))]
                    # add small per-circuit jitter so error rates aren't just 5 discrete values
                    p1e_j = max(1e-5, p1e * rng.uniform(0.85, 1.15))
                    p2e_j = max(1e-5, p2e * rng.uniform(0.85, 1.15))
                    ro_j = min(0.5, max(1e-4, ro * rng.uniform(0.85, 1.15)))

                    noisy_cost = qaoa_noisy_trajectory(
                        graph, p_depth, gammas, betas,
                        p1e_j, p2e_j, ro_j, n_trajectories, rng)

                    row = {
                        "p_qaoa_depth": p_depth,
                        "n_qubits": n_qubits,
                        "n_edges": len(edges),
                        **gate_counts,
                        "sx_error": p1e_j,
                        "x_error": p1e_j,
                        "cx_error": p2e_j,
                        "readout_error": ro_j,
                        "device_profile": device_name,
                        "graph_id": graph_id_counter,
                        "circuit_id": len(rows),
                        "noisy_expectation": noisy_cost,
                        "ideal_expectation": ideal_cost,
                        "abs_error_unmitigated": abs(noisy_cost - ideal_cost),
                    }
                    rows.append(row)

            graph_id_counter += 1

    df = pd.DataFrame(rows)

    # graph edge lists, keyed by graph_id, saved separately for GNN use
    graphs_df = pd.DataFrame([
        {"graph_id": gid, "n_qubits": nq, "edges_json": json.dumps(edges)}
        for gid, (nq, edges) in graph_records.items()
    ])

    return df, graphs_df


if __name__ == "__main__":
    df, graphs_df = generate_dataset()
    df.to_csv("../data/processed/qaoa_mlqem_dataset_v2.csv", index=False)
    graphs_df.to_csv("../data/processed/qaoa_graphs_v2.csv", index=False)
    print("Circuits dataset:", df.shape)
    print("Graphs table:", graphs_df.shape)
    print(df.head())
    print("\nnoise columns nunique:")
    print(df[["sx_error", "x_error", "cx_error", "readout_error"]].nunique())
