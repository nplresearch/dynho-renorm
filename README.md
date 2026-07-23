# The information content of network dynamics across scales

Code to renormalize networks (or hypergraphs) with a dynamical process taking place on them,
and analyze the coarse-grained dynamics via information theory.

## Code structure:

- hor_ising_contagion.py -- code to: generate hypergraphs with community structure, run (h-or) ising model and modified SIS model.
- sttc_correlation.py -- code to compute STTC correlation between pairs of neurons (ref: https://www.jneurosci.org/content/34/43/14288#sec-2);
- network_renormalization.py -- code to: compute specific heat of a network and perform Laplacian (LRG), communication distance (CDR), and phenomenological (PR) renormalization schemes;
- information_theory.py -- code to compute: (time delayed) mutual information for binary/categorical/Gaussian variables (with statistical validation) and total dynamical O-information (for h-or systems);
- utils_measures.py -- code to compute all the measures of predictability, reconstructability, emergence, effective rank, plus thepretical prediction for spectral gap and predictability gain.

## STILL MISSING:
- A notebook to produce the figures and plots.


## Refs for code
- H-or Ising model: https://journals.aps.org/pre/abstract/10.1103/hbh5-3nty
- STTC correlation: https://www.jneurosci.org/content/34/43/14288#sec-2
- Entropy estimators: https://infomeasure.readthedocs.io/en/0.5.0/guide/entropy/discrete/
- Total dynamical O-information: https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2020.595736/full
- Spectral gap: https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.108.188701
- Stable rank: https://www.nature.com/articles/s41567-023-02303-0#Sec7
- Laplacian renormalization group: https://www.nature.com/articles/s41567-022-01866-8#citeas
- Phenomenological renormalization: https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.123.178103
- Communication distance renormalization: https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.7.013065

## Refs for data

### In vitro neuronal cultures

- In vitro cultures on striped patterns: paper (https://www.cell.com/iscience/fulltext/S2589-0042(22)01952-6#sec-4-1) + repository (https://data.mendeley.com/datasets/8yp4xb6d3s/1)
- In vitro cultures on fractal patterns: repository (https://zenodo.org/records/20325258)
- Other useful refs: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012727, https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1002653
