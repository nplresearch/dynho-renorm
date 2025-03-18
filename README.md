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


### References:

##### Renormalization & Laplacians:

https://arxiv.org/pdf/2003.09734

https://www.nature.com/articles/s41567-022-01866-8

https://www.nature.com/articles/s41567-025-02784-1

https://arxiv.org/pdf/2412.12988

https://journals.aps.org/prresearch/pdf/10.1103/PhysRevResearch.7.013065


##### Info-theory:

https://link.springer.com/article/10.1007/s12064-020-00313-7

https://royalsocietypublishing.org/doi/full/10.1098/rsta.2021.0150


##### Higher-order processes:

https://arxiv.org/abs/2411.19618

https://www.nature.com/articles/s42005-021-00788-w

https://www.nature.com/articles/s41467-019-10431-6

https://arxiv.org/pdf/2104.11270

https://www.sciencedirect.com/science/article/pii/S0960077921004574

##### Reading list for bigger picture (a.k.a. Gio's dream):

https://www.nature.com/articles/s41467-024-49278-x

https://www.pnas.org/doi/10.1073/pnas.2205517119

https://www.nature.com/articles/s41567-023-02303-0

https://www.nature.com/articles/s41467-024-48020-x

https://arxiv.org/pdf/2402.00078v1

https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10794522&casa_token=UB4u2TQF5FcAAAAA:JVs-XB0XPzrnuoP6SOJh1g7Ih0v09sTHhYEQ_f8wKCo3V_CHMnq5urSy7B3bVE1Nq6IaqKeRDYgV&tag=1?tag=1

#  To-do list:
- Null laplacian model across fraction of rewired edges (i.e., across level of randomization of the Laplacian)
- Try spectral_graph_forge for co-spectral null Laplacians…
		https://arxiv.org/pdf/1801.01715
- Vary structure: number and sizes of communities - core-periphery?
- Try with different levels of magnetization (and temperatures at fixed magnetization)
- Consider Ising-Glauber dynamics at the equilibrium? (remove initial transient)
- Use contagion process instead of Ising
