# The information content of network dynamics across scales

Code to reproduce the analysis presented in "The information content of network dynamics across scales" (C. Agostinelli, B. Pereira, A. Barrat, G. Petri, 2026).
References for the methods and the data used can be found in the paper (https://arxiv.org/abs/2612.18667).

## Structure of the code:

### Scripts

- hor_ising_contagion.py -- code to generate hypergraphs with community structure, and run (higher-order) Ising model and modified SIS model.
- information_theory.py -- code to compute (time delayed) mutual information for binary/categorical/Gaussian variables (with different estimators) and total dynamical O-information (for h-or systems).
- network_renormalization.py -- code to perform communication distance coarse-graining (CDR), Laplacian renormalization (LRG), and phenomenological renormalization (PR).
- sttc_correlation.py -- code to compute STTC correlation between neurons (ref: https://www.jneurosci.org/content/34/43/14288#sec-2).
- utils_measures.py -- code to compute all measures of predictability, reconstruction, emergence, plus theoretical predictions.

### Notebooks

One for each analysis presented in the paper.
