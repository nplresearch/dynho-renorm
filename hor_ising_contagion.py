import numpy as np
import xgi
import networkx as nx
import random
from tqdm import tqdm



### --- HIGHER-ORDER SIS DYNAMICS --- ###


def simulate_sis_contagion(H, beta2, beta3, mu, T, I0):
    """
    Simulate a higher-order SIS model on the hypergraph H
    
    Parameters:
    -----------
    H: the network (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3.

    beta2 (float): infection rate through edges.

    beta3 (float): infection rate through 3-hyperedges.
    
    mu (float): recovery rate.
    
    T (int): number of time-steps.

    I0 (float): fraction of initial infected nodes (between 0 and 1).
    -----------
    
    Returns (dict): Dictionary of nodes' time series keyed by nodes' IDs.
    """

    if isinstance(H, nx.Graph):
        H1 = xgi.Hypergraph(list(H.edges))
    else:
        H1 = H.copy()

    nodes = H1.nodes
    N = len(nodes)
    # set initial conditions (1=infected, 0=healthy)
    NI0 = int(I0*N)
    state0 = [1]*NI0 + [0]*(N-NI0)
    random.shuffle(state0)
    # current state
    state = {n: x for n,x in zip(nodes, state0)}
    # time series dictionary
    TS = {n: [x] for n,x in state.items()}

    for t in tqdm(range(T)):
        for n in nodes:	
            # infected nodes may recover
            if state[n]==1:
                if random.random()<mu:
                    TS[n].append(0)
                else:
                    TS[n].append(1)
            # healty nodes may get infected
            else:   
                neig_tot = [list(j) for j in xgi.edge_neighborhood(H1, n)]
                neig2 = [i[0] for i in neig_tot if len(i)==1]
                neig3 = [i for i in neig_tot if len(i)==2]
                # pairwise contagion
                for n2 in neig2:
                    if state[n2] and random.random()<beta2:
                        TS[n].append(1)
                        break
                # if n survived to the p.wise contagion, go through h-or
                if TS[n][-1]==0:
                    for n3 in neig3:
                        if state[n3[0]] and state[n3[1]] and random.random()<beta3:
                            TS[n].append(1)
                            break
                # if no contagion happened n remains healthy
                if TS[n][-1]==0:
                    TS[n].append(0)
        # update current state
        state = {n: TS[n][-1] for n in nodes}
        
    return TS




### --- HIGHER-ORDER ISING-GLAUBER DYNAMICS WITH SYNCHONOUS UPDATE OF THE SPINS --- ###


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
    



def delta_E_n(H, J2, J3, s, n):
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
    -------

    Returns (float): The energy difference.
    """
    neig3 = []
    
    if isinstance(H, nx.Graph):
        neig2 = list(H.neighbors(n))
        
    elif isinstance(H, xgi.Hypergraph):
        neig2 = []
        for ngb in xgi.edge_neighborhood(H, n):
            if len(ngb)==1:
                neig2.append(list(ngb)[0])
            elif len(ngb)==2:
                neig3.append(list(ngb))

    # Compute current and flipped energy contributions
    Es = -J2 * np.sum([2 * delta([s[n], s[j]]) - 1 for j in neig2])
    E_flip = -J2 * np.sum([2 * delta([-s[n], s[j]]) - 1 for j in neig2])

    if len(neig3):
        Es -= J3 * np.sum([2 * delta([s[n], s[j[0]], s[j[1]]]) - 1 for j in neig3])
        E_flip -= J3 * np.sum([2 * delta([-s[n], s[j[0]], s[j[1]]]) - 1 for j in neig3])

    return E_flip - Es
    
    

def simulate_ising_glauber(H, J2, J3, T, beta=1.0, s=None):
    """
    Simulate the Ising-Glauber dynamics on a network
    or a hypergraph.

    Parameters:
    ----------
    H: the network (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3.

    J2 (float): coupling constant through edges.

    J3 (float): coupling constant through 3-hyperedges.
    
    T (int): number of time-steps.

    beta (float): inverse temperature. Default is 1.0.

    s (dict): intial conditions, i.e., spins keyed by nodes IDs.
              If None (default) spins are initialized randomly.
    ----------
    
    Returns (dict): Dictionary of time series keyed by nodes IDs.
    """
    nodes = H.nodes
    # set initial conditions
    if s is None:
        s_init = np.random.choice(a=[-1, +1], size=len(nodes))
        spins = {n: s for n,s in zip(nodes, s_init)}
    else:
        spins = s.copy()
    TS = {n: [s] for n,s in spins.items()}
    
    for t in tqdm(range(T)):
        to_flip = []
        for n in nodes:
            dE = delta_E_n(H, J2, J3, spins, n)
            p = 1. / ( 1. + np.exp(beta * dE) )
            # succesful flip
            if np.random.random() < p:
                to_flip.append(n)

        for n in to_flip:
            spins[n] *= -1
        for n in nodes:
            TS[n].append(spins[n])

    return (TS)



### --- MODELS TO GENERATE HYPERGRAPHS WITH COMMUNITIES AND TO RANDOMIZE A HYPERGRAPH --- ###


def community_hypergraph(community_sizes, p, sizes, seed=None):
    """
    Generates a hypergraph with community structure.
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
            # I extract a new random number only if the edge is accepted
            rnd = np.random.random()

    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    H.add_edges_from(edges)
    return H    




def flag_hypergraph(Gr, ns, seed=None):
    
    """
    Generate a flag (or clique) hypergraph from a
    NetworkX graph by replacing cliques with hyperedges.

    Parameters
    ----------
    Gr : Networkx Graph.

    ns: can be either list of int where the s-th entry is the number of (s+3)-cliques 
        promoted to hyperedges; or list of floats, where each entry is the fraction of
        total cliques to be promoted at that order.

    Returns
    -------
    H : the clique-promoted Hypergraph in xgi format.
    """
    G = Gr.copy()
    
    if seed is not None:
        np.random.seed(seed)

    cliques = []
    for clq in nx.enumerate_all_cliques(G):  # sorted by size
        if len(clq) <= 2: continue           # don't add singletons nor pairs
        elif len(clq) <= len(ns)+2:
            cliques.append(clq)
        else: break

    # store cliques per order
    cliques_s = defaultdict(list)
    for x in cliques:
        cliques_s[len(x)].append(x)
    
    if isinstance(ns[0], float):
        for i in range(len(ns)):
            ns[i] = int(ns[i]*len(cliques_s[i+3]))
            
    hedges_to_add = []       # list of cliques to promote
    edges_to_remove = set()  # when promoting a clique, remove the original (pairwise) edges            

    for i, nc in enumerate(ns):        
        if nc==0: continue
        s = i + 3  # clique size
        # select cliques to promote
        idxs = np.random.choice(len(cliques_s[s]), nc, replace=False)
        to_add = [cliques_s[s][idx] for idx in idxs]
        hedges_to_add += to_add
        edges_to_remove |= set([e for j in to_add for e in combinations(j, 2)])
            
    nodes = G.nodes()
    G.remove_edges_from(list(edges_to_remove))
    edges_G = G.edges()
    H = xgi.Hypergraph()
    H.add_nodes_from(nodes)
    H.add_edges_from(edges_G)
    H.add_edges_from(hedges_to_add)
    
    return H



def randomized_hypergraph(H, f, seed=None):
    """
    A ranodmized version of the input hypergraph/network H.
    This function reshuffle a fraction 'f' of hyperdges in H,
    placing them randomly over the nodes while preserving their sizes.

    Parameters:
    -------------
    H (xgi.Hypergraph or networkx.Graph) : the input hypergraph or network.

    f (float) : the fraction of hyperedges to reshuffle.

    seed (int): seed for random choices.
    -------------

    Returns: the reshuffled hypergraph.
    """
    if seed is not None:
        np.random.seed(seed)

    if isinstance(H, nx.Graph):
        H1 = xgi.Hypergraph(list(H.edges))
    else:
        H1 = H.copy()

    nodes = list(H1.nodes)
    edges = [sorted(list(i)) for i in H1.edges.members()]
    ne = int(f*len(edges))
    idxs_to_shuff = np.random.choice(len(edges), ne, replace=False)
    sizes = [len(edges[i]) for i in idxs_to_shuff]
    H2 = H1.copy()
    H2.remove_edges_from(idxs_to_shuff)
    i=0
    while i < len(idxs_to_shuff):
        e = set(np.random.choice(nodes, size=sizes[i], replace=False))
        # avoid double edges
        if e not in H2.edges.members():
            H2.add_edge(e)
            i+=1

    if isinstance(H, nx.Graph):
        H2 = xgi.to_graph(H2)
        
    return H2
