import numpy as np
import networkx as nx
from itertools import combinations
from hoi.core import get_mi
from hoi.metrics import SynergyphiID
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



def tdmi(x, var='binary', base=2, delay=1):
    """
    Compute the time-delayed mutual information of a variable x.
    By default, the variable is considered as binary and the base
    of the logarithm to compute the entroies is 2.
    By default, the time delay is 1.
    If var=='real', the mutual information is computed via
    gaussian copula method (see HOI documentation).
    """

    if var=='binary':
        tdmi = mi_binary(x[:-delay], x[delay:], base=base)
        return tdmi
        
    elif var=='real':
        y = np.atleast_2d(x[:-delay])
        z = np.atleast_2d(x[delay:])
        func = get_mi(method='gc', base=base)
        return func(z,y)



def mi_binary(x, y, base=None):
    """
    Fast computation of mutual information between two binary variables x and y
    with arbitrary binary values (e.g., {-1, +1}).

    Parameters:
    - x, y: array-like of binary values (must contain only two unique values)
    - base: logarithmic base for entropy

    Returns:
    - Mutual Information I(X;Y)
    """
    x = np.asarray(x)
    y = np.asarray(y)

    # Ensure binary inputs
    x_vals, x_inv = np.unique(x, return_inverse=True)
    y_vals, y_inv = np.unique(y, return_inverse=True)

    if len(x_vals) > 2 or len(y_vals) > 2:
        raise ValueError("Both x and y must be binary variables")

    # Fast joint count using bincount on flattened 2D indices
    joint_indices = 2 * x_inv + y_inv  # Maps (x,y) pairs to [0, 1, 2, 3]
    joint_counts = np.bincount(joint_indices, minlength=4).reshape(2, 2)
    joint_probs = joint_counts / joint_counts.sum()

    x_probs = joint_probs.sum(axis=1)
    y_probs = joint_probs.sum(axis=0)

    H_x = entropy(x_probs, base=base)
    H_y = entropy(y_probs, base=base)
    H_xy = entropy(joint_probs.flatten(), base=base)

    return H_x + H_y - H_xy



def edge_synergy(G, TS, method='binning', base=2, delay=1):
    """
    Compute the synergy between the time series of pairs of connected nodes in G, 
    according to the Phi-ID framework. It also computes the synergy of pairs
    of disconnected nodes, as a comparison.
    The number of random pairs considered is equal to the number of edges in G
    when possible (that is, if G is not too dense).

    Parameters:
    -----------
    G (networkx.Graph): network whose edges are considered to compute the synergy. 

    TS (dict): dictionary of time series keyed by node IDs. The IDs must
               correspond to the nodes' labels in G.

    method (str): the method to compute the entropies, depending on the 
                  nature of the variables. By default it is  'binning',
                  for binary variables. In case of real-valued variables,
                  use 'gc' (or other methods supported by HOI).

    base: the base of the logarithm to compute the mutual information
          (default=2).

    delay: the delay for the time-delayed mutual information (default=1).
    ---------

    Returns: syn_e, syn_null - pair of np.array containing the list of
             synergies between edges and synergies between disconnected
             nodes respectively.
    """
    # relabel nodes and time series (for PhiID multiplets)
    map_no = {new: old for new,old in enumerate(G.nodes)}
    map_on = {old: new for new,old in map_no.items()}
    G1 = nx.relabel_nodes(G, map_on)
    TS_arr = np.array([TS[map_no[n]] for n in map_no.keys()])
    
    # compute edge synery
    synPhiID = SynergyphiID(TS_arr.T, multiplets=list(G1.edges))
    syn_e = synPhiID.fit(tau=delay, maxsize=2, method=method, base=base)

    # extract pairs of disconnected nodes (if any)
    edges = [tuple(sorted(e)) for e in G1.edges]
    N = len(G1.nodes)
    if len(edges)< N*(N-1)*0.5:
        all_pairs = list(combinations(sorted(G1.nodes), 2))
        pairs_left = list( set(all_pairs) - set(edges) )
        n_pairs = np.min([len(pairs_left), len(edges)])
        idxs = list(np.random.choice(len(pairs_left), n_pairs))
        rand_pairs = [pairs_left[j] for j in idxs]
        # compute null synergy
        synPhiID = SynergyphiID(TS_arr.T, multiplets=rand_pairs)
        syn_null = synPhiID.fit(method='binning', maxsize=2)
    else:
        syn_null = np.array([])
        print('Complete graph, no pairs of disconnected nodes. Returning an empty syn_null.')

    return (syn_e.flatten(), syn_null.flatten())
