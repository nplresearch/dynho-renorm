import xgi
import numpy as np



def community_hypergraph(community_sizes, p, sizes, seed=None):
    """
    Generates a hypergraph with community structure.
    Each hyperedge of size "sizes[i]" is assigned to one of the communities with 
    probability p and in this case it involves only nodes in the community
    (nodes chosen at random). In this case the community is chosen at random.
    With probability 1-p the hyperedges includes nodes randomly chosen
    within the whole set of nodes.

    Parameters:
    -------------
    community_sizes (list of int):
        list containing the number of nodes in each community.
        The total number of nodes in the hypergraph is N=sum(communities).

    p (float):
        probability that a hyperedge invoves only nodes of a given community.

    sizes (list of int):
        list containing the sizes of the hyperedges. The total number of
        hyperedges in the hypergraph is E=sum(sizes).

    seed (int):
        seed for random number generator.
    """

    if seed is not None:
        np.random.seed(seed)
        
    nodes = range(sum(community_sizes))
    edges = []
    offset = 0
    comms = []
    for l in community_sizes:
        comms.append( list(range(offset, offset+l)) )
        offset = comms[-1][-1] + 1
        
    i = 0
    rnd = np.random.random()
    while i<len(sizes):
        s = sizes[i]
        # edge assigned to a community
        if rnd<p:
            # select community c
            idx = np.random.choice(len(comms))
            c = comms[idx]
            e = list( np.random.choice(c, size=s, replace=False) )
        # edge assigned to random nodes
        else:
            e = list( np.random.choice(nodes, size=s, replace=False) )
        e.sort()
        if not e in edges:
            edges.append(e)
            i+=1
            # to avoid possible bias when communities get dense
            # I extract a new random number only if the edge is accepted
            rnd = np.random.random()

    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    H.add_edges_from(edges)
    return H          
        