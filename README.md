# The information content of network dynamics across scales

Code to renormalize networks (or hypergraphs) with a dynamical process taking place on them,
and analyze the coarse-grained dynamics via information theory.

## Structure of the code:

- hor_ising_contagion.py -- code to generate hypergraphs with community structure, and run (higher-order) Ising model and modified SIS model.
- information_theory.py -- code to compute (time delayed) mutual information for binary/categorical/Gaussian variables (with different estimators) and total dynamical O-information (for h-or systems).
- network_renormalization.py -- code to perform communication distance coarse-graining (CDR), Laplacian renormalization (LRG), and phenomenological renormalization (PR).
- sttc_correlation.py -- code to compute STTC correlation between neurons (ref: https://www.jneurosci.org/content/34/43/14288#sec-2);
- utils_measures.py -- code to compute all measures of predictability, reconstruction, emergence, plus theoretical predictions.
