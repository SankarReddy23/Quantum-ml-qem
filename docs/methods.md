# Simulation and evaluation methods

## Circuit reconstruction and new measurements

recover.py replays seed 7, including random draws for 120 trajectories to advance the generator. It checks the three noise parameters against each v2 row. The resulting angles are saved in angles.json in circuit ID order as [gammas, betas]. verify.py checks them. Only v2 supplies the graph definitions. Each of 125 graph IDs has four draws at each depth 1–3, on 4–8 qubits. The cost on a bit string is the number of edges with different endpoint bits. Initial H gates are followed in each layer by CX–RZ(2 gamma)–CX per edge and RX(2 beta) on every qubit, matching the repository convention. The angles are random. The task estimates expected cut size at fixed angles and does not optimize Max-Cut.

Qiskit Statevector supplies the ideal value. Aer density-matrix runs independently compute the probability distribution at each scale 1, 2 and 3. The v2 sx_error and cx_error columns are interpreted as depolarizing channel strengths on H/RX and CX respectively. RZ is ideal. Independent symmetric readout flips are modeled as X errors immediately before computational-basis sampling. All three parameters scale linearly. These are synthetic choices, not measured gate infidelities or a reproduction of the v2 trajectory noise. See https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.noise.depolarizing_error.html for the channel definition.

NumPy draws 2,048 multinomial shots from each distribution using seed [42, circuit_id, scale]. Another 4,096 draws at scale 1 extend the single-setting budget to 6,144. counts.jsonl.gz stores counts indexed by integer basis state, with qubit 0 the least significant bit. circuits.csv includes exact means (mean1–3) for diagnostics and sampled results (scale1–3). Linear ZNE uses the fitted intercept (4 y1 + y2 − 2 y3)/3. It assumes access to adjustable noise parameters. Readout corrects the measured cut C to m/2 + (C − m/2)/(1 − 2r)^2 for m edges and known symmetric flip probability r.

## Evaluation

Each graph topology, including all relabelings and isolated vertices, stays in one outer fold. NetworkX exact isomorphism gives 93 classes. All 1,500 rows receive one out-of-fold prediction per model per budget. See predictions.csv. Models use actual gate counts and depths before readout, graph size, layer count, noise parameters and the sampled noisy cost. IDs, exact means, ideal labels and derived errors are excluded from inputs. Standardization is fit inside training folds. The stack uses inner grouped five-fold predictions and linear regression. MLP early stopping uses an internal row split within training. Model settings are in evaluate.py.

scores.csv reports pooled circuit-level errors. gain_pct is relative MAE reduction versus raw at the same budget. low and high bound a 95% percentile interval for absolute MAE saved from 5,000 paired graph-class bootstrap resamples. These intervals condition on fitted predictions and a single shot seed. They exclude refitting uncertainty and multiple-comparison correction. wins is the fraction strictly better than raw. Equal shot counts exclude training and simulation overhead. No speedup follows from this protocol.

## Secondary classification analysis

For each graph with m edges, a uniform random partition has expected cut m/2. We label the ideal expectation positive when it exceeds m/2. The decision uses the predicted expected cut divided by m, rounded to 12 decimals, with a strict threshold above 0.5. A tie is negative. The label says nothing about whether mitigation improved that particular estimate.

We evaluate the same held-out predictions without fitting a classifier. There are 572 positives and 928 negatives. Accuracy counts all correct decisions. Precision is the fraction of predicted positives that are correct. Recall is the fraction of true positives recovered. F1 is their harmonic mean. The ROC curve varies the threshold on the continuous predicted cut fraction. This score is not a probability.

Readout correction multiplies the deviation from m/2 by a positive factor. This preserves the sign and gives the same binary decisions as the unmitigated estimate. Different readout rates can still change the ranking across circuits and therefore ROC AUC.

## Related work

- Liao et al., [Machine Learning for Practical Quantum Error Mitigation](https://arxiv.org/abs/2309.17368v2).
- Patil et al., [Machine Learning Approach towards Quantum Error Mitigation for Accurate Molecular Energetics](https://arxiv.org/abs/2504.07077v1).

Their observables and error measures differ from expected cut size. The numerical comparisons here use the same held-out circuits within this project.
