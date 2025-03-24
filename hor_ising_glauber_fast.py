import numpy as np
import xgi
import networkx as nx
from tqdm import tqdm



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
    H: the netowrk (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3.

    J2 (float): coupling constant through edges.

    J3 (float): coupling constant through 3-hyperedges.

    s (dict): dictionary containing the values of spins keyed by node IDs.

    n (node ID): spin to flip.
    -------

    Returns (float): The energy differece.
    """
    
    if isinstance(H, nx.Graph):
        neig2 = H.neighbors(n)
        neig3 = []
    else:
        neig_tot = [list(j) for j in xgi.edge_neighborhood(H, n)]
        neig2 = [i[0] for i in neig_tot if len(i)==1]
        neig3 = [i for i in neig_tot if len(i)==2]
    
    Es = - J2 * np.sum( [2 * delta([s[n], s[j]]) - 1 for j in neig2] )
    E_flip = - J2 * np.sum( [2 * delta([-s[n], s[j]]) - 1 for j in neig2] )
    if neig3:
        Es -= J3 * np.sum([2 * delta([s[n], s[j[0]], s[j[1]]]) - 1 for j in neig3])
        E_flip -= J3 * np.sum([2 * delta([-s[n], s[j[0]], s[j[1]]]) - 1 for j in neig3])
    
    return (E_flip - Es)
    

def simulate_ising_glauber(H, J2, J3, T, beta=1.0, s=None):
    """
    Simulate the Ising-Glauber dynamics on a network
    or a hypergraph.

    Parameters:
    ----------
    H: the netowrk (nx.Graph) or hypergraph (xgi.Hypergraph)
       with hyperedge sizes 2 and 3.

    J2 (float): coupling constant through edges.

    J3 (float): coupling constant through 3-hyperedges.
    
    T (int): number of time-steps.

    beta (float): inverse temperature. Default is 1.0.

    s (dict): intial conditions, i.e., spins keyed by nodes IDs.
              If None (default) spins are inizialized randomly.
    ----------
    
    Returns (dict): Dictionary of timeseries keyed by nodes IDs.
    """
    nodes = H.nodes
    # set initial conditions
    if s is None:
        s_init = np.random.choice(a=[-1, +1], size=len(nodes))
        spins = {n: s for n,s in zip(nodes, s_init)}
    TS = {n: [s] for n,s in spins.items()}
    
    for t in tqdm(range(T)):
        to_flip = []
        for n in nodes:
            dE = delta_E_n(H, J2, J3, spins, n)
            p = 1. / ( 1. + np.exp(beta * dE) )
            # succesfu flip
            if np.random.random() < p:
                to_flip.append(n)

        for n in to_flip:
            spins[n] *= -1
        for n in nodes:
            TS[n].append(spins[n])

    return (TS)
    