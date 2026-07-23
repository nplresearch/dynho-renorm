import numpy as np
import xgi
import networkx as nx
import random



# ---------------------------------------------------------------------------
# HYPERGRAPHS WITH COMMUNITIES
# ---------------------------------------------------------------------------


def community_hypergraph(community_sizes, p, sizes, seed=None):
    """
    Generates a hypergraph with non-overlapping communities.
    Each hyperedge of size "sizes[i]" is assigned to one of the communities with 
    probability p and in this case it involves only nodes in the community
    (nodes chosen at random). In this case the community is chosen at random.
    With probability 1-p the hyperedge includes nodes randomly chosen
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
        hyperedges in the hypergraph is E=len(sizes).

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
            # extract a new random number only if the edge is accepted
            rnd = np.random.random()

    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    H.add_edges_from(edges)
    return H    




# ---------------------------------------------------------------------------
# HIGHER-ORDER ISING DYNAMICS
# ---------------------------------------------------------------------------



def delta(x):
    """
    Returns 1 if all elements of x are equal, 0 otherwise.

    Parameters:
    ----------
    x : list
        A list of elements.

    Returns:
    -------
    int
        1 if all elements of x are equal, 0 otherwise.
    """
    return int(x.count(x[0]) == len(x))
    


def delta_E_n(H, J2, J3, s, n, symmetry):
    """
    Returns the delta of energy between the system 'H' with spin values 's'
    and the same configuration but with spin 'n' flipped.
    Does not modify the value of spin 'n' in 's'.

    Parameters:
    ----------
    H: the network (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3.

    J2 (float): coupling constant through edges.

    J3 (float): coupling constant through 3-hyperedges.

    s (dict): dictionary containing the values of spins keyed by node IDs.

    n (node ID): spin to flip.

    symmetry (bool): whether to use a Hamiltonian that preserves the symmetry 
                     for spin inversion (default True). It affects the 
                     computation of the energy of the higher-order trianges.
    -------

    Returns (float): The energy difference E(-n) - E(n).
    """
    neig3 = []
    
    if isinstance(H, nx.Graph):
        if nx.is_weighted(H):
            # edge weights keyed by neighbors' ids
            w_dict = {e[1]: e[2]['weight'] for e in H.edges(n, data=True)}
        else:
            neig2 = list(H.neighbors(n))
        
    elif isinstance(H, xgi.Hypergraph):
        neig2 = []
        for ngb in xgi.edge_neighborhood(H, n):
            if len(ngb)==1:
                neig2.append(list(ngb)[0])
            elif len(ngb)==2:
                neig3.append(list(ngb))

    if isinstance(H, nx.Graph):
        if nx.is_weighted(H):
            dE = 2 * J2 * sum([s[n]*s[j]*w for j,w in w_dict.items()])
        else:
            dE = 2 * J2 * sum([s[n]*s[j] for j in neig2])
    else:
        dE = 2 * J2 * sum([s[n]*s[j] for j in neig2])
        
    if symmetry:
        dE += 2 * J3 * sum( [delta([s[n], s[j[0]], s[j[1]]]) - delta([-s[n], s[j[0]], s[j[1]]]) for j in neig3] )
    else:
        dE += 2 * J3 * sum( [s[n]*s[j[0]]*s[j[1]] for j in neig3] )
    
    return dE



def run_ising(H, J2, J3, T, beta=1.0, s=None, algorithm='glauber', update='synch', symmetry=False, h_ext=0., seed=None):
    """
    Simulate the Ising dynamics on a network or a hypergraph.

    Parameters:
    ----------
    H: the network (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3. Pairwise networks can also be weighted,
       in which case the coupling between nodes i and j is J2 * w_ij.

    J2 (float): coupling constant through edges.

    J3 (float): coupling constant through 3-hyperedges.
    
    T (int): number of time-steps.

    beta (float): inverse temperature. Default is 1.0.

    s (dict): intial conditions, i.e., spins keyed by nodes IDs.
              If None (default) spins are initialized randomly.

    algorithm: type of dynamics. Can be either 'glauber' (default)
               or 'hastings'.

    update: how to update the spins. Can be 'synch' (default)
            for synchronous update, 'asynch' for asynchronous,
            or 'hybrid' for synchronous update of non-neighboring
            nodes (as described in https://arxiv.org/abs/2401.11588).

    symmetry (bool): whether to preserve or not the symmetry for spin
                     inversion (default True). It affects the computation
                     of the energy of the higher-order triangles.

    h_ext (float): external magnetic field (default=0).

    seed (int): seed for random number generator.
    ----------
    
    Returns (dict): Dictionary of time series keyed by nodes' IDs.
    """

    if seed is not None:
        np.random.seed(seed)
            
    nodes = list(H.nodes)
    if isinstance(H, nx.Graph):
        neighbors_dict = {n: list(H.neighbors(n)) for n in nodes}
    else:
        neighbors_dict = {n: list(H.nodes.neighbors(n)) for n in nodes}

    # set initial conditions
    if s is None:
        s_init = np.random.choice(a=[-1, +1], size=len(nodes))
        spins = {n: s for n,s in zip(nodes, s_init)}
    else:
        spins = s.copy()
    TS = {n: [s] for n,s in spins.items()}
    
    for t in range(T):
        np.random.shuffle(nodes)
        if update=='hybrid':
            # select set of non-neighboring nodes
            pot_flips = []
            no_flip = set()
            for n in nodes:
                if n not in no_flip:
                    pot_flips.append(n)
                    no_flip |= set(neighbors_dict[n])
        else:
            pot_flips = nodes

        to_flip = []
        for n in pot_flips:
            dE = delta_E_n(H, J2, J3, spins, n, symmetry)
            # add external field
            dE += 2 * h_ext * spins[n]
            if algorithm=='glauber':
                p = 1. / ( 1. + np.exp(beta * dE) )
            elif algorithm=='hastings':
                p = np.exp(-beta * dE)
            # succesful flip
            if np.random.random() < p:
                if update=='synch':
                    to_flip.append(n)
                elif update=='asynch' or update=='hybrid':
                    spins[n] *= -1

        if update=='synch':
            for n in to_flip:
                spins[n] *= -1
                
        for n in nodes:
            TS[n].append(spins[n])

    return (TS)




# ---------------------------------------------------------------------------
# MODIFIED SIS DYNAMICS
# ---------------------------------------------------------------------------



def run_mSIS(G, beta, T, I0, seed=None):
    """
    Simulate a modified SIS model, without spontaneous recovery.
    The recovery probability is equal to the probability of not
    getting infected again by the neighbors. So, the only 
    parameter is beta.
    
    Parameters:
    -----------
    G (nx.Graph): the network.

    beta (float): infection rate.
    
    T (int): number of time-steps.

    I0 (float): fraction of initial infected nodes (between 0 and 1).

    seed (int): seed for random number generator.
    -----------
    
    Returns (dict): Dictionary of nodes' time series keyed by nodes' IDs.
    """

    if seed is not None:
        random.seed(seed)
        
    nodes = G.nodes
    N = len(nodes)
    # set initial conditions (1=infected, 0=healthy)
    NI0 = int(I0*N)
    state0 = [1]*NI0 + [0]*(N-NI0)
    random.shuffle(state0)
    # current state
    state = {n: x for n,x in zip(nodes, state0)}
    # time series dictionary
    TS = {n: [x] for n,x in state.items()}

    for t in range(T):
        for n in nodes:	
            I_neigs = [x for x in G.neighbors(n) if state[x]==1]
            infection = False
            for nI in I_neigs:
                if random.random() < beta:
                    TS[n].append(1)
                    infection = True
                    break
            if not infection:
                TS[n].append(0)

        # update current state
        state = {n: ts[-1] for n,ts in TS.items()}
        
    return TS
    