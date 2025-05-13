import numpy as np
import networkx as nx
from tqdm import tqdm
from hoi.core import get_mi
from scipy.stats import entropy
from itertools import combinations



def tdmi_G_rec(TS, method='binning', delay=1, base=2):
    """
    METHOD 1.
    """
    edges = []
    tdmis = {n: tdmi_asym(TS[n], TS[n], method=method, base=base, delay=delay) for n in TS.keys()}
    
    for i in tqdm(TS.keys()):
        for j in TS.keys():

            if i==j:
                continue
            tdmi_ij = tdmi_asym(TS[i], TS[j], method=method, base=base, delay=delay)
            tdmi_ji = tdmi_asym(TS[j], TS[i], method=method, base=base, delay=delay)      
            if tdmis[i] < tdmi_ij and tdmis[j] < tdmi_ji:
                edges.append((i,j))

    G_rec = nx.Graph(edges)
    
    return G_rec



### THIS IS THE ONE WORKING!!

def tdmi_matrix_thr(TS, method='binning', delay=1, base=2):
    """
    Time delayed mutual information matrix between pairs of nodes.
    The entry (i,j) is the tdmi between node i and j. The matrix is not
    symmetric.
    """
    TS = np.asarray(TS)
    N, T = TS.shape
    
    TDMI = np.zeros((N,N))
    for i in tqdm(range(N-1)):
        for j in range(i+1,N):
            x = tdmi_asym(TS[i], TS[j], method=method, base=base, delay=delay)
            y = tdmi_asym(TS[j], TS[i], method=method, base=base, delay=delay)
            TDMI[j,i] = max((x,y))
            TDMI[i,j] = TDMI[j,i]

    return TDMI

###


def tdmi_G_rec_thr(TS, thr, method='binning', delay=1, base=2):
    """
    METHOD 2.
    """
    edges = []
    nodes = list(TS.keys())
    
    for i in tqdm(range(len(nodes))):
        for j in range(i+1, len(nodes)):
            
            tdmi_ij = tdmi_asym(TS[nodes[i]], TS[nodes[j]], method=method, base=base, delay=delay)
            tdmi_ji = tdmi_asym(TS[nodes[j]], TS[nodes[i]], method=method, base=base, delay=delay)     
        
        if tdmi_ij > thr or tdmi_ji > thr:
            edges.append((i,j))

    G_rec = nx.Graph(edges)
    
    return G_rec




def tdmi_asym(x, y, method='binning', base=2, delay=1):
    """
    Compute the time-delayed mutual information between two variables x, y.
    
    Parameters:
    - x, y: 1D or 2D array (shape: [n_samples] or [n_samples, n_timepoints])
    - method: 'binning' (default) for binary variables, or 'gc' for 
              real-valued variables. If 'gc', the mutual information
              is computed via gaussian copula method (see HOI documentation).
    - base: base of the logarithm for entropy (default =2).
    - delay: time delay to compute MI between x[:-delay] and x[delay:] (default =1).

    Returns:
    - Time-delayed mutual information I(x(t); x(t+delay))
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    if x.ndim == 1:
        x1, x2 = x[:-delay], y[delay:]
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

