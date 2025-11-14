import numpy as np
import pandas as pd
import networkx as nx
from tqdm import tqdm
from hoi.core import get_mi
from scipy.stats import entropy
from math import exp
from scipy.special import gammaln, logsumexp
from utils_predictability import mi_binary_1d



#### CODE TO RECONSTRUCT THE NETWORK FROM TIME SERIES, USING TIME-DELAYED MUTUAL INFO ####


def tdmi_asym(x, y, base=2, delay=1):
    """
    Compute the time-delayed mutual information between two variables x, y.
    
    Parameters:
    - x, y: 1D or 2D array (shape: [n_samples] or [n_samples, n_timepoints])
    - base: base of the logarithm for entropy (default =2).
    - delay: time delay to compute MI between x[:-delay] and x[delay:] (default =1).

    Returns:
    - Time-delayed mutual information I(x(t); y(t+delay))
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    if x.ndim == 1:
        x1, x2 = x[:-delay], y[delay:]
        return mi_binary_1d(x1, x2, base=base)
            
    elif x.ndim == 2:
        x1, x2 = x[:, :-delay], x[:, delay:]
        return mi_binary_2d(x1, x2, base=base)



def TDMI_matrix(TS, delay=1, base=2):
    """
    Time delayed mutual information matrix between pairs of nodes.
    The entry (i,j) is the max between the tdmi between node i and j
    and the tdmi between node j and i. The matrix is symmetric, but
    the returned object has the lower triangluar part filled with zeros,
    Meaning that it is an upper triangular matrix.
    """
    nodes = sorted(TS.keys())
    N = len(nodes)
    TDMI = np.zeros((N,N))
    
    for i in tqdm(range(N-1)):
        n1 = nodes[i]
        for j in range(i+1,N):
            n2 = nodes[j]
            x = tdmi_asym(TS[n1], TS[n2], base=base, delay=delay)
            y = tdmi_asym(TS[n2], TS[n1], base=base, delay=delay)
            TDMI[i,j] = max((x,y))

    return TDMI



def Reconstruct_G(TS, E0, TDMI=None):
    """
    Reconstruct a network from observational time series TS.
    TS is the dictionary of the time series keyed by nodes' IDs.
    The method computes the TDMI matrix between nodes and then 
    binarize it through a threshold.
    E0 is the number of edges in the original network.
    """
    nodes = sorted(TS.keys())
    N = len(nodes)
    if TDMI is None:
        TDMI = TDMI_matrix(TS)
    # find threshold that gives exactly E0 edges in G_rec
    vals = sorted(TDMI.flatten())
    thr = vals[-E0]
    adj_rec = np.where(TDMI>thr, 1, 0)
    # indices (i,j) for which  TDMI_{i,j} == thr
    idxs = np.where(TDMI==thr)
    # set to track edges with tdmi==thr
    n_left = set(range( len(idxs[0]) ))
    while sum(sum(adj_rec)) < E0:
        n = np.random.choice(list(n_left))
        n_left -= {n}
        i = idxs[0][n]
        j = idxs[1][n]
        adj_rec[i,j] = 1

    G_rec = nx.from_numpy_array(adj_rec)
    # match node IDs between original and reconstructed network
    mapping = {i: nodes[i] for i in range(N)}
    nx.relabel_nodes(G_rec, mapping, copy=False)

    return G_rec



#### CODE TO COMPUTE (NORMALIZED) JACCARD SIMILARITY BETWEEN ORIGINAL AND RECONSTRUCTED NETWORK ####


def log_factorial(n):
    return gammaln(n + 1) 
    

def expected_random_jaccard(G):
    """
    Computes the expected Jaccard similarity between the network G
    and its reshuffled (or randomly reconstructed) version G', given
    that G and G' have the same number of edges.
    """
    N = G.number_of_nodes()
    E = G.number_of_edges()
    Em = int( N * (N-1) / 2 )
    # Compute log of numerator: (E! * (Em - E)!)^2
    log_numerator = 2 * (log_factorial(E) + log_factorial(Em - E))
    
    # Compute log of denominator: Em!
    log_denominator = log_factorial(Em)
    
    log_prefactor = log_numerator - log_denominator

    # Compute log of each term in the inner sum
    log_terms = []
    for s in range(1, E + 1):
        try:
            log_term = (
                log_factorial(s - 1) +
                log_factorial(Em + s - 2 * E) +
                2 * log_factorial(E - s)
            )
            log_terms.append(-log_term)
        except Exception:
            continue

    # Compute log(inner_sum) using log-sum-exp trick
    log_inner_sum = logsumexp(log_terms)

    # Final log(E[S])
    log_expected_S = log_prefactor + log_inner_sum
    expected_S = exp(log_expected_S)

    # Convert to expected Jaccard
    expected_J = expected_S / (2 * E - expected_S)
    return expected_J



def jaccard_similarity(G1, G2):
    """
    Jaccard similarity between the set of edges of two networks.
    """
    e1 = {tuple(sorted(i)) for i in G1.edges}
    e2 = {tuple(sorted(i)) for i in G2.edges}
    num = len( set.intersection(e1, e2) )
    denom = len( set.union(e1, e2) )

    return num/denom





#### CODE TO COMPUTE DYNAMICAL O-INFORMATION (TO RECONSTRUCT H-OR INTERACTIONS) ####




def dyn_o_info_tot(data, m=1, base=2):
    """
    Calculates the total dynamical o_information of a dataset.
    Variabes are assumed to be binary.

    Parameters
    ----------
    data : numpy.ndarray
        The input data array of shape (N, M), where N is the number of variables
        and M is the number of samples.
    m : int, optional
        The time delay between the variables. Default is 1.
    base : int
        The logarithmic base for the computation of entropies. Default is 2.
        
    Returns
    -------
    dyn_o : float
        The total dynamical o_information value.
    """
    X = np.asarray(data)
    X = X.T

    dyn_o = 0

    for i in range(len(X[0, :])):
        dyn_o += o_information_lagged_boot(X[:, i], np.delete(X, i, axis=1), m=m, base=base)

    return dyn_o




def o_information_lagged_boot(Y, X, m=1, base=2):
    """
    Calculates the dynamical o_information of a dataset.

    Parameters
    ----------
    Y : numpy.ndarray
        The input data array for the target variable.
    X : numpy.ndarray
        The input data array for the driver variables.
    m : int, optional
        The time delay between the variables. Default is 1.
    base : int
        The logarithmic base for the computation of entropies. Default is 2.

    Returns
    -------
    o : float
        The dynamical o_information value.

    """

    indstart = [0]
    chunklength = len(X[:, 0])
    if chunklength == 0:
        indsample = np.arange(len(Y))
    else:
        nchunks = int(np.floor(len(Y) / chunklength))
        indstart = indstart[0:nchunks]
        indsample = np.zeros(nchunks * chunklength)
        for istart in range(nchunks):
            indsample[(istart) * chunklength : (istart + 1) * chunklength] = np.arange(
                indstart[istart], indstart[istart] + chunklength
            )

    indsample = indsample.astype("int32")

    Y = Y[indsample]
    X = X[indsample, :]

    N, M = X.shape

    n = N - m
    X0 = np.zeros((n, m, M))
    Y0 = np.zeros((n, m))
    y = np.array([Y[m:]])
    for i in range(n):
        for j in range(m):
            Y0[i, j] = Y[m - j + i - 1]
            for k in range(M):
                X0[i, j, k] = X[m - j + i - 1, k]

    X0_reshaped = np.reshape(np.ravel(X0, order="F"), (n, m * M), order="F").T
    Y0 = Y0.T

    o = -(M - 1) * get_cmi(y, X0_reshaped, Y0, base=base)

    for k in range(M):
        X = np.delete(X0, k, axis=2)
        X_reshaped = np.reshape(np.ravel(X, order="F"), (n, m * (M - 1)), order="F").T
        o = o + get_cmi(y, X_reshaped, Y0, base=base)

    return o




def get_cmi(x, y, z, biascorrect=True, base=2):
    """Conditional Mutual Information between two variables
    conditioned on a third. Variables are assumed to be binary.

    Parameters
    ----------
    x : numpy.ndarray
        First variable samples, rows correspond to dimensions/variables.
        (Samples first axis)
    y : numpy.ndarray
        Second variable samples, rows correspond to dimensions/variables.
        (Samples first axis)
    z : numpy.ndarray
        Conditioning variable samples, rows correspond to dimensions/variables.
        (Samples first axis)
    biascorrect : bool (default=True)
        Specifies whether bias correction should be applied to
        computation of the entropy. Is applied only for the "lin_est"
        and the "gcmi" estimator.
    base : float, int or None
        The logarithmic base to use for calculating the entropy.
        If None, the natural logarithm is used.
        Default is None.

    Returns
    -------
    MI : float
        The conditional mutual information between x and y conditioned on z.
    """

    x = np.atleast_2d(x)
    y = np.atleast_2d(y)
    z = np.atleast_2d(z)
    if x.ndim > 2 or y.ndim > 2 or z.ndim > 2:
        raise ValueError("x, y and z must be at most 2d")

    # joint variable
    xyz = np.vstack((x, y, z))
    xz = np.vstack((x, z))
    yz = np.vstack((y, z))

    xyz = xyz - xyz.mean(axis=1)[:, np.newaxis]
    xz = xz - xz.mean(axis=1)[:, np.newaxis]
    yz = yz - yz.mean(axis=1)[:, np.newaxis]

    # entropies in nats
    HZ = entropy_binary(z, base=base)
    HXZ = entropy_binary(xz, base=base)
    HYZ = entropy_binary(yz, base=base)
    HXYZ = entropy_binary(xyz, base=base)

    # MI in bits
    MI = HXZ + HYZ - HXYZ - HZ
    
    return MI




def entropy_binary(X, base=2, axis=1):
    """
    Compute the entropy of a multivariate variable X.

    Parameters
    ----------
    X : numpy.ndarray
        Binary variable with one or more dimensions.
        Each row represents a different dimension, and 
        each column represents a different sample.
    base : float, int or None
        The logarithmic base to use for calculating the entropy.
        If None, the natural logarithm is used. Default is 2.
    axis : int
        The axis along which the entropy is calculated. Default is 1.

    Returns
    -------
    ent : float
        The entropy of the multivariate categorical variable X.
        The entropy is estimated using the function scipy.stats.entropy()
    """

    if len(X.shape) == 1:
        ent = entropy(np.unique(X, return_counts=True)[1], base=base)
    else:
        ent = entropy(np.unique(X, return_counts=True, axis=axis)[1], base=base)

    return ent





#### CODE TO COMPUTE O-INFORMATION ####



def get_entropy_cat(data):

    """
    This function takes as imput a time series matrix, where each row is the history of one variable, 
    hence number of columns = number of time points.
    Returns the entropy of the distribution (with log2), the prob. of each configuration being its frequency accross the time series.
    NOTE: the variables must be categorical, meaning that they can take one of a limited number of possible values.
    This mean that continuous variables have to be discretized in bins before calling this function.
    """
    X = data.T
    
    # fixing for the particular case of a monovariate distribution
    if len(X.shape) == 1:
        col_names = ['node{}'.format(0)]
        
    else:
        # Generate list of column names
        col_names = ['variable{}'.format(i) for i in range(X.shape[1])]
    
    df = pd.DataFrame(X, columns=col_names)

    # Group by configuration and count occurrences
    counts = df.groupby(col_names).size().reset_index(name='occurrence')
    counts['frequency'] = counts['occurrence'] / X.shape[0]
        
    # Frequency of each configuration of the system
    frequencies = np.array(counts['frequency']) 

    # Compute entropy
    H=0.0
    for p in frequencies:
        H -= p*np.log2(p)
        
    return H




def get_gaussian_entropy (data):
    """
    This function takes as imput a time series matrix, where each row is the history of one variable, 
    hence number of columns = number of time samples.
    Returns the entropy of a normal distribution (with log2), for wich exist an analytical epression. 
    Mean and variance are computed from the time series. Works also with monovariate gaussian pdf.
    """

    if len(data.shape) == 1:      # fixing for the case of monovariate normal pdf
        mean = np.mean(data)      # mean value
        var=np.var(data)          # variance
        entropy = 0.5*np.log2(np.e) * ( 1.0 + np.log(2.0*np.pi*var) )
        
    else:    
        mean = np.mean(data, axis=1)  # mean values vector
        cov = np.cov(data)            # covariance matrix
        det = np.linalg.det(cov)      # determinant of the covariance matrix
        dim = data.shape[0]
        entropy = 0.5*np.log2(np.e) * ( np.log(det) + dim*(1.0 + np.log(2.0*np.pi)) )
    
    return entropy






def get_O_info(X, entropy_func=get_entropy_cat) :
    
    """
    This function takes as imput: 1) a time series matrix, where each row is the history of one variable, 
    hence number of columns = number of time samples; 2) a function for entropy calculation. By default,
    the function 'get_entropy_cat' is used, where probabilities are computed as frequencies along the time series.
    Returns the O-information (float) of the time series (for the whole system).
    NOTE: the variables must be categorical if the 'get_entropy_cat' function is used.
    """
    X = np.asarray(X)
    n, m = X.shape
    o = (n-2)*entropy_func(X)
    
    for j in range(n):
        X1 = np.delete(X, j, axis=0)
        o = o + entropy_func(X[j,:]) - entropy_func(X1)
    
    return o