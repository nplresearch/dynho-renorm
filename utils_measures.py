import numpy as np
import networkx as nx
import math
from tqdm import tqdm
from collections import defaultdict
from scipy.special import gammaln, logsumexp
from scipy.stats import entropy
from dynamical_renormalization import renormalize_structure, renormalize_dynamics



def tdmi_gain_th_MOU(N, Q, p_in, p_out, c, a=1):

    gs = a + c*N*p_out
    gf = a + c*N*(p_in + (Q-1)*p_out) / Q
    
    r_macro = np.exp(-gs)
    r_micro = ( gf * np.exp(-gs) + (N/Q-1) * gs * np.exp(-gf) ) / (gf + (N/Q-1) * gs)

    return np.log2( (1-r_micro**2) / (1-r_macro**2) ) / 2.


    
def find_p_in_p_out(mu, E, nb, sb):
    """
    Computes the values of p_in and p_out for an SBM
    network with nb blocks of equal size sb and expected
    number of edges E.
    """
    N = nb * sb
    p_in = (2*E) / ( ( mu * (N - sb) + (sb-1) ) * N )
    p_out = mu * p_in
    
    return p_in, p_out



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

    

def tdmi_binary(x, y, base=2, delay=1):
    """
    Fast computation of mutual information between two 1-D binary variables x and y
    with arbitrary binary values (e.g., {-1, +1}).

    Parameters:
    - x, y: array-like of binary values (must contain only two unique values)
    - base: logarithmic base for entropy (default =2).
    - delay: time delay to compute MI between x[:-delay] and x[delay:] (default =1).

    Returns:
    - Time-delayed mutual information I(x(t); y(t+delay))
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    x1, x2 = x[:-delay], y[delay:]
    
    x_vals, x_inv = np.unique(x1, return_inverse=True)
    y_vals, y_inv = np.unique(x2, return_inverse=True)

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



def binarize_ts(TS):
    """
    Binarize real-valued time series with respect to the average.
    """
    TS_bin = dict()
    for k in TS.keys():
        mean = np.mean(TS[k])
        TS_bin[k] = np.where(TS[k]>mean, 1, 0)

    return TS_bin



def tdmi_gauss(x, y, base=2, delay=1):
    x1 = x[:-delay]
    x2 = y[delay:]

    rho = np.corrcoef(x1, x2)[0, 1]

    # numerical safety: clip rho into valid range
    rho = np.clip(rho, -1 + 1e-12, 1 - 1e-12)

    mi = -0.5 * np.log(1 - rho**2)

    return mi / np.log(base)






#### CODE TO COMPUTE MEASURES OF PREDICTABILITY AND EMERGENCE ACROSS RENORMALIZATION



def get_results_emergence(G, L, TS, exp_min, exp_max, n_taus=50, ag_rule='majority', tdmi=tdmi_binary, N_break=1, base=2, delay=1):
    """
    Function to compute main quantities for predictability and emergence across renormalization:
    node tdmi, causal decoupling (CD), downward causation (DC), and magnetization (M, average and std).
    For a description of the parameters check docstring of renormalize_dynamics() and tdmi_binary()
    (or tdmi_gauss()).
    """
    tdmi_lists = []
    ac_lists = []
    CD_lists = []
    DC_lists = []
    M_mean = []
    M_std = []
    tau_list = []
    # auxiliary dictionaries to store results from previous renorm step,
    # to avoid multiple computations of same tdmi, CD, DC.
    tdmi_prev = dict()
    ac_prev = dict()
    CD_prev = dict()
    DC_prev = dict()
    nm_prev = dict()
    N_prev = 0
    tau_space = np.logspace(exp_min, exp_max, n_taus)
    
    for tau in tqdm(tau_space):

        G_new, nodes_mapping = renormalize_structure(G, L, tau)
        N_new = len(G_new.nodes)
        # if there are too few nodes left, stop renormalization
        if N_new < N_break:
            break
        # check number of nodes in renormalized network for this tau
        # and skip if already done in previous iteration
        if N_new == N_prev or N_new==len(G):
            continue
            
        tau_list.append(tau)
        N_prev = N_new
        TS_new = renormalize_dynamics(G, L, TS, tau, ag_rule, nodes_mapping)
        
        tdmi_dict = dict()
        ac_dict = dict()
        CD_dict = dict()
        DC_dict = dict()
    
        for macro_n, micro_ns in nodes_mapping.items():
            # to avoid multiple useless computation
            # copy results for same macronodes from previous tau
            if macro_n in nm_prev.keys() and nm_prev[macro_n]==micro_ns:
                tdmi_dict[macro_n] = tdmi_prev[macro_n]
                ac_dict[macro_n] = ac_prev[macro_n]
                if len(micro_ns)>1:
                    CD_dict[macro_n] = CD_prev[macro_n]
                    DC_dict[macro_n] = DC_prev[macro_n]
            else:
                TS_macro = TS_new[macro_n]
                macro_tdmi = tdmi(TS_macro, TS_macro)
                tdmi_dict[macro_n] = macro_tdmi
                ac_dict[macro_n] = autocorrelation(TS_macro)
                # compute CD and DC only for true macronodes
                if len(micro_ns)>1:
                    TS_micro = [TS[i] for i in micro_ns]
                    tdmi_micro_macro = [tdmi(ts, TS_macro) for ts in TS_micro]
                    cd = ( macro_tdmi - max(tdmi_micro_macro) )
                    CD_dict[macro_n] = cd
                    xx = [ ( tdmi(TS_macro, TS[i]) - max([tdmi(X_j, TS[i]) for X_j in TS_micro]) )
                         for i in micro_ns ]
                    DC_dict[macro_n] = max(xx)
        # store results
        tdmi_lists.append( [i for i in tdmi_dict.values()] )
        ac_lists.append( [i for i in ac_dict.values()] )
        CD_lists.append( [i for i in CD_dict.values()] )
        DC_lists.append( [i for i in DC_dict.values()] )
        # store values of previous time step
        nm_prev = nodes_mapping.copy()
        tdmi_prev = tdmi_dict.copy()
        ac_prev = ac_dict.copy()
        CD_prev = CD_dict.copy()
        DC_prev = DC_dict.copy()
        
        # average order parameter (± std) across renormalization
        A = [i for i in TS_new.values()]
        M = np.sum(A, axis=0) / N_new
        M_mean.append( np.mean(M) )
        M_std.append( np.std(M, ddof=1) )

        # if there is just one node left, stop renormalization
        if N_new==1:
            break

    results = {
        'tdmi': tdmi_lists,
        'ac': ac_lists,
        'CD': CD_lists,
        'DC': DC_lists,
        'M_avg': M_mean,
        'M_std': M_std,
        'tau_list': tau_list
    }
    
    return results
    





#### CODE TO RECONSTRUCT THE NETWORK FROM TIME SERIES, USING TIME-DELAYED MUTUAL INFO ####



def TDMI_matrix(TS, tdmi_func=tdmi_binary, base=2, delay=1):
    """
    Time delayed mutual information matrix between pairs of nodes.
    The entry (i,j) is the max between the tdmi between node i and j
    and the tdmi between node j and i. The matrix is symmetric, but
    the returned object has the lower triangluar part filled with zeros,
    Meaning that it is an upper triangular matrix.

    Parameters:
    --------------
    - TS (dict): time series keyes by nodes' IDs
    - tdmi_func (function): function to compute the time-delayed mutual information
                            Can be either "tdmi_binary" or "tdmi_gauss" for binary 
                            or gaussian variables respectively.
    - base (int): logarithmic base for entropy (default =2).
    - delay (int): time delay to compute MI between x[:-delay] and x[delay:] (default =1).
    --------------
    Returns:
    - Time-delayed mutual information I(x(t); y(t+delay))
    """
    nodes = sorted(TS.keys())
    N = len(nodes)
    TDMI = np.zeros((N,N))
    
    for i in tqdm(range(N-1)):
        n1 = nodes[i]
        for j in range(i+1,N):
            n2 = nodes[j]
            x = tdmi_func(TS[n1], TS[n2], base=base, delay=delay)
            y = tdmi_func(TS[n2], TS[n1], base=base, delay=delay)
            TDMI[i,j] = max((x,y))

    return TDMI



def TDMI_matrix_square(TS, tdmi_func=tdmi_binary, base=2, delay=1):
    """
    Same as before, but for a np.array data matrix.
    The returned matrix is symmetric, with zeros 
    on the diagonal.
    """
    
    N = TS.shape[0]
    TDMI = np.zeros((N,N))
    
    for i in tqdm(range(N-1)):
        for j in range(i+1,N):
            x = tdmi_func(TS[i], TS[j], base=base, delay=delay)
            y = tdmi_func(TS[j], TS[i], base=base, delay=delay)
            TDMI[i,j] = max((x,y))
            TDMI[j,i] = TDMI[i,j]

    return TDMI



def binarize_matrix(X, m):
    """
    Binarize an upper-triangular matrix (X) replacing the
    m largest values with ones and the other with zeros.
    """
    
    # find threshold that gives exactly the m largest values
    vals = sorted(X.flatten())
    thr = vals[-m]
    A = np.where(X>thr, 1, 0)
    
    # indices (i,j) for which  X_{i,j} == thr
    idxs = np.where(X==thr)
    # set to track edges with tdmi==thr
    n_left = set(range( len(idxs[0]) ))
    
    while sum(sum(A)) < m:
        n = np.random.choice(list(n_left))
        n_left -= {n}
        i = idxs[0][n]
        j = idxs[1][n]
        A[i,j] = 1

    return A
    


def Reconstruct_G(TS, E0, tdmi_func=tdmi_binary, base=2, delay=1, TDMI=None, weighted=False):
    """
    Reconstruct a network from observational time series TS.
    TS is the dictionary of the time series keyed by nodes' IDs.
    The method computes the TDMI matrix between nodes, if it is not passed
    as an argument ('TDMI'). Then, it is binarized so to have a number
    E0 of edges, E0 being the number of edges in the original network.
    'tdmi_func' specifies the function to compute the tdmi; can be either
    'tdmi_binary' for binary variables (default) or 'tdmi_gauss' for
    gaussian-like variables.
    If 'weighted'==True, the reconstruted network will be weighted instead
    of being thresholded and binarized (and E0 is ignored).
    """
    nodes = sorted(TS.keys())
    N = len(nodes)
    if TDMI is None:
        TDMI = TDMI_matrix(TS, tdmi_func, base, delay)
        
    if weighted:
        adj_rec = TDMI
    else:
        adj_rec = binarize_matrix(TDMI, E0)

    G_rec = nx.from_numpy_array(adj_rec)
    # match node IDs between original and reconstructed network
    mapping = {i: nodes[i] for i in range(N)}
    nx.relabel_nodes(G_rec, mapping, copy=False)

    return G_rec



def Reconstruct_G_sequence(G, L, TS, tau_space, ag_rule='majority', tdmi=tdmi_binary, base=2, delay=1):
    """
    Computes the sequence of renormalized networks (or hypergraphs) and the sequence of reconstructed
    networks inferred by the coarse-grained time series.
    See docstring of the function renormalize_dynamics() and Reconstruct_G() for 
    more details on the renormalization and reconstruction procedures respectively.

    Parameters:
    -------------
    G: Starting network (or hypergraph).
    L: Laplacian matrix to use for the renormalization.
    TS: Time series dictionary keyed by nodes; IDs.
    tau_space: list of tau values for renormalization.
    ag_rule: aggregation rule to merge time series, either 'majority' or 'avg'.
    tdmi: function to compute the time-delayed mutual information between variables.
    base: base for the logarithm (default is 2).
    delay: time lag for the tdmi (default is 1).
    ------------
    
    Returns: (G_list, G_rec_list) two lists containing (i) the sequence of renormalized networks;
    (ii) the sequence of networks reconstructed from the renormalized time series.

    NOTE: by default variables are considered binary, so that ag_rule='majority' and
    tdmi=tdmi_binary.
    """
    G_list, G_rec_list = [], []
    # keep results at previous tau value to avoid multiple computation
    nm_prev = dict()
    tdmi_pairs_prev = defaultdict(dict)
    
    for tau in tau_space:
        
        G_new, TS_new, nodes_mapping = renormalize_dynamics(G, L, TS, tau, ag_rule)
        N = len(G_new.nodes)
        E0 = len(G_new.edges)
        nodes = sorted(TS_new.keys())
        tdmi_pairs = defaultdict(dict)
        TDMI = np.zeros((N,N))
        
        for i in tqdm(range(N-1)):
            n1 = nodes[i]
            
            for j in range(i+1,N):
                n2 = nodes[j]
                
                # if already computed at previus tau-step just copy values
                if n1 in nm_prev.keys() and n2 in nm_prev.keys():
                    if set(nm_prev[n1]) == set(nodes_mapping[n1]) and set(nm_prev[n2]) == set(nodes_mapping[n2]):
                        x = tdmi_pairs_prev[n1][n2]
                        y = tdmi_pairs_prev[n2][n1]
                else:
                    x = tdmi(TS[n1], TS[n2], base=base, delay=delay)
                    y = tdmi(TS[n2], TS[n1], base=base, delay=delay)
                    
                tdmi_pairs[n1][n2] = x
                tdmi_pairs[n2][n1] = y    
                TDMI[i,j] = max((x,y))

        adj_rec = binarize_matrix(TDMI, E0)

        G_rec = nx.from_numpy_array(adj_rec)
        # match node IDs between original and reconstructed network
        mapping = {i: nodes[i] for i in range(N)}
        nx.relabel_nodes(G_rec, mapping, copy=False)
        
        G_list.append(G_new)
        G_rec_list.append(G_rec)

        tdmi_pairs_prev = tdmi_pairs.copy()
        nm_prev = nodes_mapping.copy()

    return (G_list, G_rec_list)
    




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
    expected_S = math.exp(log_expected_S)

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




# --- The next two functions are no longer useful --- #

def jaccard_similarity_hor(H1, H2):
    """
    Jaccard similarity between the set of 3-hyperedges of two hypergraphs H1, H2.
    """
    e1 = {tuple(sorted(i)) for i in H1.edges.filterby("size",3).members()}
    e2 = {tuple(sorted(i)) for i in H2.edges.filterby("size",3).members()}
    num = len( set.intersection(e1, e2) )
    denom = len( set.union(e1, e2) )

    return num/denom

def expected_random_F1(H):
    """
    Computes the expected F1 score for a random reconstruction
    of the higher-order triangles in H, given that we know the
    exact number of triangles.
    """
    N = H.num_nodes
    E = len(H.edges.filterby('size', 3))
    Em = int( N * (N-1) * (N-2) / 6 )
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
    expected_S = math.exp(log_expected_S)

    # Convert to expected F1 score: 2TP / (2TP + FN +FP) -- with FN=FP by construction
    expected_F1 = expected_S / ( expected_S + (E - expected_S) )
    
    return expected_F1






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



def get_cmi(x, y, z, base=2):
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

    HZ = entropy_binary(z, base=base)
    HXZ = entropy_binary(xz, base=base)
    HYZ = entropy_binary(yz, base=base)
    HXYZ = entropy_binary(xyz, base=base)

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
