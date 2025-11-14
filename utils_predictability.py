import numpy as np
from scipy.stats import entropy
import math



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

    

def tdmi(x, base=2, delay=1):
    """
    Compute the time-delayed mutual information of a binary variable x.
    
    Parameters:
    - x: 1D or 2D array (shape: [n_timepoints] or [2, n_timepoints])
    - base: base of the logarithm for entropy (default =2).
    - delay: time delay to compute MI between x[:-delay] and x[delay:] (default =1).

    Returns:
    - Time-delayed mutual information I(x(t); x(t+delay))
    """
    x = np.asarray(x)
    
    if x.ndim == 1:
        x1, x2 = x[:-delay], x[delay:]
        return mi_binary_1d(x1, x2, base=base)
            
    elif x.ndim == 2:
        x1, x2 = x[:, :-delay], x[:, delay:]
        return mi_binary_2d(x1, x2, base=base)

    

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



def binarize_ts(TS):
    """
    Binarize real-valued time series with respect to the average.
    """
    TS_bin = dict()
    for k in TS.keys():
        mean = np.mean(TS[k])
        TS_bin[k] = np.where(TS[k]>mean, 1, 0)

    return TS_bin



def tdmi_gauss(x, y, delay=1):
    """
    Compute the time-delayed mutual information between two gaussian varibales.
    """
    x1 = x[:-delay] 
    x2 = y[delay:]
    # mutual info between x1 and x2 
    H1 = np.log( np.sqrt(2. * math.pi * math.e) * np.std(x1) )
    H2 = np.log( np.sqrt(2. * math.pi * math.e) * np.std(x2) )
    sigma = np.cov( np.vstack((x1,x2)) )
    H12 = np.log( 2. * math.pi * math.e * np.sqrt(np.linalg.det(sigma)) )

    return H1 + H2 - H12
