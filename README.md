# higher-order dynamical renormalization

Code to renormalize hypergraphs with a dynamical process taking place on them.
Question: is there a correspondece between the structural scale (defined by a peak in the specific heat of the network/hypergraph)
and the informational scale of the dynamics (that can be measured by information-theory metrics, such as time-delayed mutual information) ?

### Pipeline:

1) Create a structure (network or hypergraph).
2) Simulate a dynamical process (e.g. Ising model).
3) Compute the Laplacian related to the network/hypergraph (multi-order Laplacian in case of hypergraph).
4) Perform the Laplacian-driven renormalization of the structure and the dynamics.
5) Aggregate the time series of the nodes that have been merged in 4), choosing a suitable aggregation rule (e.g., majority vote for binary variables).
6) Measure information-theory quantities (e.g. time-delayed mutual information or temporal autocorrelation) related to the coarse-grained time series, and see how these measures vary as a function of the renormalization parameter $\tau$ (i.e., diffusion time).

Last but not least: compare the results with a suitable null model.

How the results depend on the coarse-graining scheme?


### References:

##### Renormalization:

https://www.nature.com/articles/s41567-022-01866-8

https://journals.aps.org/prresearch/pdf/10.1103/PhysRevResearch.7.013065

https://arxiv.org/pdf/2412.12988

https://www.nature.com/articles/s41567-023-02303-0

https://arxiv.org/pdf/2411.09098

https://arxiv.org/pdf/1809.08461


##### Info-theory:

https://link.springer.com/article/10.1007/s12064-020-00313-7

https://royalsocietypublishing.org/doi/full/10.1098/rsta.2021.0150

https://royalsocietypublishing.org/doi/full/10.1098/rsta.2021.0246


##### Network reconstruction/predictability:

https://www.nature.com/articles/s41467-024-49278-x

https://www.pnas.org/doi/10.1073/pnas.2205517119

https://www.nature.com/articles/s41467-024-48020-x

https://arxiv.org/pdf/2501.01437

https://arxiv.org/pdf/2402.00078v1

[https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10794522&casa_token=UB4u2TQF5FcAAAAA:JVs-XB0XPzrnuoP6SOJh1g7Ih0v09sTHhYEQ_f8wKCo3V_CHMnq5urSy7B3bVE1Nq6IaqKeRDYgV&tag=1?tag=1
](https://ieeexplore.ieee.org/document/10794522)

https://arxiv.org/abs/2503.17546

https://arxiv.org/pdf/2008.00520

https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.134.137402

#  To-do list:
- Simulate the Ising model on a real-world network that has a structural scale and see if results hold.
- Both for Ising model on SBM and on empricial networks, if we renormalize through another scheme based on time series, i.e. structure-blind, (see below) do we recover an informational scale? If so, one could think of apply the method to (brain) data and look for possible characteristic scales emerging from the renormalization of the time seires, without knowing the underlying network of interactions.
    - renorm_1: compute a similarity (or distance) matrix of the signals (correlation or mutual-info) -> do some clustering -> the dendrogram corresponds to a coarse-graining scheme;
    - renorm_2: threshold the similarity matrix to build the network (functional connectivity graph) -> laplacian-based renormalization;
    - renorm_3: keep the similarity matrix and just moving the threshold gives a hierarchy of aggregation (the threshold acts as the diffusive time $\tau$ in the LRG approach).

