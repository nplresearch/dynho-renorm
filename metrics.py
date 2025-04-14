import numpy as np
import networkx as nx
from itertools import combinations
from hoi.core import get_mi
from hoi.metrics import SynergyphiID, RedundancyphiID
from scipy.stats import entropy



def autocorrelation(x, m=1):
    """
    Compute the temporal autocorrelation function 'C' of a binary time series x_t.
    For variables taking values {-1,1} it can be written as <x_t x_{t+m}>_t.
    If the two possible values are others, they are first converted into {-1,1}
    (without modifying the input in place). 

    Parameter:
    ----------
    x (list): the time series.

    m (int): time lag (default=1).
    ----------

    Return (float): the value of the temporal autocorrelation of x.
    """
    # extract one of the two values
    x1 = list(set(x))[0]
    # convert values to -1, +1
    y = np.array(x)
    y = np.where(y==x1, 1, -1)
    ac = np.dot(y[:-m], y[m:]) / (len(y)-1) 
    
    return ac



def tdmi(x, method='binning', base=2, delay=1):
    """
    Compute the time-delayed mutual information of a variable x.
    
    Parameters:
    - x: 1D or 2D array (shape: [n_samples] or [n_samples, n_timepoints])
    - method: 'binning' (default) for binary variables, or 'gc' for 
              real-valued variables. If 'gc', the mutual information
              is computed via gaussian copula method (see HOI documentation).
    - base: base of the logarithm for entropy (default =2).
    - delay: time delay to compute MI between x[:-delay] and x[delay:] (default =1).

    Returns:
    - Time-delayed mutual information I(x(t); x(t+delay))
    """
    x = np.asarray(x)
    
    if x.ndim == 1:
        x1, x2 = x[:-delay], x[delay:]
        if method == 'binning':
            return mi_binary_1d(x1, x2, base=base)
        elif method == 'gc':
            x1 = np.atleast_2d(x1)
            x2 = np.atleast_2d(x2)
            func = get_mi(method='gc', base=base)
            return func(x1, x2)
            
    elif x.ndim == 2:
        x1, x2 = x[:, :-delay], x[:, delay:]
        if method == 'binning':
            return mi_binary_2d(x1, x2, base=base)
        elif method == 'gc':
            func = get_mi(method='gc', base=base)
            return func(x1, x2)


def mi_binary_1d(x, y, base=2):
    """
    Fast computation of mutual information between two 1-D binary variables x and y
    with arbitrary binary values (e.g., {-1, +1}).

    Parameters:
    - x, y: array-like of binary values (must contain only two unique values)
    - base: logarithmic base for entropy

    Returns:
    - Mutual Information I(X;Y)
    """
    x_vals, x_inv = np.unique(x, return_inverse=True)
    y_vals, y_inv = np.unique(y, return_inverse=True)

    joint_indices = 2 * x_inv + y_inv  # Encode joint states (0-3)
    joint_counts = np.bincount(joint_indices, minlength=4).reshape(2, 2)
    joint_probs = joint_counts / joint_counts.sum()

    px = joint_probs.sum(axis=1)
    py = joint_probs.sum(axis=0)
    pxy = joint_probs.flatten()

    Hx = entropy(px, base=base)
    Hy = entropy(py, base=base)
    Hxy = entropy(pxy, base=base)

    return Hx + Hy - Hxy



def mi_binary_2d(x, y, base=2):
    """
    Mutual information between 2D binary variables (shape: (2, T))
    """
    x_enc = encode_binary_matrix(x)
    y_enc = encode_binary_matrix(y)

    joint_counts = np.histogram2d(x_enc, y_enc, bins=4, range=[[0, 3], [0, 3]])[0]
    joint_probs = joint_counts / joint_counts.sum()

    px = joint_probs.sum(axis=1)
    py = joint_probs.sum(axis=0)
    pxy = joint_probs.flatten()

    Hx = entropy(px, base=base)
    Hy = entropy(py, base=base)
    Hxy = entropy(pxy, base=base)

    return Hx + Hy - Hxy
    

def encode_binary_matrix(arr):
    """
    Map 2-row binary array to single integer per column in [0, 3]
    """
    # Get unique values for each row
    u0 = np.unique(arr[0])
    u1 = np.unique(arr[1])
    
    # Map each row to 0/1
    m0 = {u0[0]: 0}
    m1 = {u1[0]: 0}
    if len(u0)>1:
        m0[u0[1]] = 1
    if len(u1)>1:
        m1[u1[1]] = 1
    
    b0 = np.vectorize(m0.get)(arr[0])
    b1 = np.vectorize(m1.get)(arr[1])
    
    return 2 * b0 + b1  # 2-bit binary code → [0, 3]




def two_nodes_PhiID(G, TS, method='binning', base=2, delay=1):
    """
    Compute the time-delayed mutual information, synergy, and redundancy  
    between the time series of pairs of connected nodes in G, according to the
    Phi-ID framework. It also computes tdmi, syn, red of pairs of disconnected
    nodes, as a comparison. The number of random pairs considered is equal to
    the number of edges in G when possible (that is, if G is not too dense).

    Parameters:
    -----------
    G (networkx.Graph): network whose edges are considered to compute the metrics. 

    TS (dict): dictionary of time series keyed by node IDs. The IDs must
               correspond to the nodes' labels in G.

    method (str): the method to compute the entropies, depending on the 
                  nature of the variables. By default it is 'binning',
                  for binary variables. In case of real-valued variables,
                  use 'gc' (or other methods supported by the HOI package).

    base: the base of the logarithm to compute the entropies (default=2).

    delay: the delay for the time-delayed mutual information (default=1).
    ---------

    Returns: a dictionary containing the results. Keys are: 'tdmi','syn','red','tdmi_rand','syn_rand','red_rand'.
    """
    # compute edge tdmi
    e_tdmi = []
    for e in G.edges:
        x = np.array([ TS[e[0]], TS[e[1]] ])
        e_tdmi.append( tdmi(x, method=method, base=base, delay=delay) )
        
    # relabel nodes and time series (for PhiID multiplets)
    map_no = {new: old for new,old in enumerate(G.nodes)}
    map_on = {old: new for new,old in map_no.items()}
    G1 = nx.relabel_nodes(G, map_on)
    TS_arr = np.array([TS[map_no[n]] for n in map_no.keys()])
    
    # compute edge syn and red
    synPhiID = SynergyphiID(TS_arr.T, multiplets=list(G1.edges))
    redPhiID = RedundancyphiID(TS_arr.T, multiplets=list(G1.edges))
    syn = synPhiID.fit(tau=delay, maxsize=2, method=method, base=base)
    red = redPhiID.fit(tau=delay, maxsize=2, method=method, base=base)

    # extract pairs of disconnected nodes (if any)
    edges = [tuple(sorted(e)) for e in G1.edges]
    N = len(G1.nodes)
    if len(edges)< N*(N-1)*0.5:
        all_pairs = list(combinations(sorted(G1.nodes), 2))
        pairs_left = list( set(all_pairs) - set(edges) )
        n_pairs = np.min([len(pairs_left), len(edges)])
        idxs = list(np.random.choice(len(pairs_left), n_pairs))
        rand_pairs = [pairs_left[j] for j in idxs]

        # compute tdmi of random pairs
        e_tdmi_rand = []
        for rp in rand_pairs:
            x = np.array([ TS_arr[rp[0]], TS_arr[rp[1]] ])
            e_tdmi_rand.append( tdmi(x, method=method, base=base, delay=delay) )
        # compute syn and red of random pairs
        synPhiID = SynergyphiID(TS_arr.T, multiplets=rand_pairs)
        redPhiID = RedundancyphiID(TS_arr.T, multiplets=rand_pairs)
        syn_rand = synPhiID.fit(tau=delay, maxsize=2, method=method, base=base)
        red_rand = redPhiID.fit(tau=delay, maxsize=2, method=method, base=base)
        
    else:
        e_tdmi_rand = np.array([])
        syn_rand = np.array([])
        red_rand = np.array([])
        print('Complete graph, no pairs of disconnected nodes. Returning empty lists of tdmi, syn, red.')

    results = {
        'tdmi': e_tdmi,
        'syn': syn,
        'red': red,
        'tdmi_rand': e_tdmi_rand,
        'syn_rand': syn_rand,
        'red_rand': red_rand
    }

    return results

