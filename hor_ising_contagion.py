import numpy as np
import xgi
import networkx as nx
import random
from tqdm import tqdm


### --- PAIRWISE PROPORTIONAL CONTAGION DYNAMICS --- ###


def simulate_proportional_contagion(G, beta, mu, T, I0):
    """
    Simulate a proportional contagion model on the network G.
    In this model, the probability for a healthy node to get infected is
    given by: beta times the fraction of infected neighbors. Similarly,
    the recover probability is: mu times the fraction of healthy neighbors
    of the node. This means that you cannot recover if all of your
    neighbors are infected, and vice-versa.
    
    Parameters:
    -----------
    G (nx.Graph): the network.

    beta (float): infection rate.
    
    mu (float): recovery rate.
    
    T (int): number of time-steps.

    I0 (float): fraction of initial infected nodes (between 0 and 1).
    -----------
    
    Returns (dict): Dictionary of nodes' time series keyed by nodes' IDs.
    """
    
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

    for t in tqdm(range(T)):
        for n in nodes:	
            neig = list(G.neighbors(n))
            I_neig_ratio = len([x for x in neig if state[x]]) / len(neig)
            # infected nodes may recover
            if state[n]:
                if random.random() < mu*(1. - I_neig_ratio):
                    TS[n].append(0)
                else:
                    TS[n].append(1)
            # healty nodes may get infected
            elif not state[n]:   
                if random.random() < beta*I_neig_ratio:
                    TS[n].append(1)
                else:
                    TS[n].append(0)
        # update current state
        state = {n: TS[n][-1] for n in nodes}
        
    return TS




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
    
    if isinstance(H, nx.Graph):
        # Standard graph: 2-body interactions only
        neig2 = list(H.neighbors(n))
        neig3 = []  # No 3-body terms
    elif isinstance(H, xgi.Hypergraph):
        # Hypergraph: may have both 2- and 3-body interactions
        neig2 = []
        neig3 = []

        for hedge in xgi.edge_neighborhood(H, n):
            hedge = list(hedge)
            others = [x for x in hedge if x != n]

            if len(hedge) == 2 and len(others) == 1:
                neig2.append(others[0])
            elif len(hedge) == 3 and len(others) == 2:
                neig3.append(others)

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
    