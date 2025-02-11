# higher-order dynamical renormalization

Code to renormalize hypergraphs with a dynamical process taking place on them.

### Pipeline:

1) Create a structure (hypergraph, for now only with hyperedges of size 2 and 3).
2) Simulate a dynamical process (for now an Ising model, with variables defined only on nodes).
3) Choose a laplacian related to the hypergraph (for now the multi-order laplacian described in https://arxiv.org/pdf/2003.09734).
4) Perform the renormalization of the hypergraph, according the scheme introduced in https://www.nature.com/articles/s41567-022-01866-8 and in https://arxiv.org/abs/2401.11298.
5) Aggregate the time series of the nodes that have been merged in 4), choosing a suitable aggregation rule (for now, average for real-valued varables or majority vote for binary ones).
6) Measure information-theory quantities (i.e. time-delayed mutual information) related to the coarse-grained time series, and see how these measures vary as a function of the renormalization parameter $\tau$ (a.k.a. diffusion time).

Last but not least: compare the results with a suitable null model. 
Possibilities: perform the renormalization randomly instead of the diffusion-driven approach; simulate a new dynamical process on the renormalized hypergraph instead of aggregating the original time series.
Finally, check if the info-theory measures give the same outcome as for the pipeline above.
