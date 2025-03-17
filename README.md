# higher-order dynamical renormalization

Code to renormalize hypergraphs with a dynamical process taking place on them.
Question: is there a correspondece between the structural scale (defined by a peak in the specific heat of the hypergraph)
and the informational scale of the dynamics (that can be measured by information-theory metrics, such as time-delayed mutual information) ?

### Pipeline:

1) Create a structure (hypergraph).
2) Simulate a dynamical process (for now an Ising model, with variables defined only on nodes and sizes of interaction 2,3).
3) Choose a laplacian related to the hypergraph (for now the multi-order laplacian).
4) Perform the renormalization of the hypergraph.
5) Aggregate the time series of the nodes that have been merged in 4), choosing a suitable aggregation rule (for now, average for real-valued varables or majority vote for binary ones).
6) Measure information-theory quantities (i.e. time-delayed mutual information) related to the coarse-grained time series, and see how these measures vary as a function of the renormalization parameter $\tau$ (a.k.a. diffusion time).

Last but not least: compare the results with a suitable null model. 
Possibilities: perform the renormalization randomly instead of the diffusion-driven approach; simulate a new dynamical process on the renormalized hypergraph instead of aggregating the original time series.
Finally, check if the info-theory measures give the same outcome as for the pipeline above.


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


#  To-do list:

- Try with contagion processes instead of Ising model (simplagion or threshold models).
- Increase number and sizes of communities for both pairwise network and 3-uniform hypergraph.
- Try h-or process but renormalized with pairwise laplacian.
- Measure autocorrelation instead of time-delayed mutual information: $\langle x_t x_{t+1} \rangle_{t \in T} - \langle x_t \rangle^2$
