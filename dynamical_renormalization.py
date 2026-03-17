import xgi
import networkx as nx
import numpy as np
import random
from collections import Counter
from scipy.linalg import expm
from scipy.sparse._csr import csr_array



def compute_heat(L, tau_space): 
    """""
    Compute the specific heat of a hypergraph for a list of values of 'tau', 
    the renormalization parameter, as described in "Villegas et al., Nat.Phys. (2023)"
    
    Parameters:
    --------------
    L (np.array or scipy.sparse) : NxN Laplacian matrix associated to the hypergraph, 
                                   where N is the number of nodes in H.
    tau_space (list) : list containing the values of the renormalization parameter for
                       computing the specific heat.
    --------------
    
    Returns (np.array): the values of the specific heat at each tau.
    
    Note: since the specific heat is computed with finite differences instead of derivatives, it
          is not defined in the last tau-point. This implies len(specific_heat) = len(tau_space)-1.
          The returned values of the specific heat are multiplied for a log(N) factor. 
    """""
    if isinstance(L, csr_array):
        L1 = L.todense()
    else:
        L1 = L
    N = L1.shape[0]
    S = np.zeros(len(tau_space))
    D = np.linalg.eigvalsh(L1)
    
    for t in range(len(tau_space)):
        tau = tau_space[t]
        mu = np.zeros(N)
        
        for i in range(N):
            mu[i] = 1. / np.sum(np.exp(-tau * (D - D[i])))
        
        mu = mu[mu > 0]
        S[t] = -np.sum(mu * np.log(mu)) / np.log(N)
    
    specific_heat = -( np.diff(S) / np.diff(np.log(tau_space)) )* np.log(N)
    
    return specific_heat




def merge_nodes(H, nodes):
    """
    Merge a group of nodes into a single macronode. Every hyperedge involving at least
    one of the original nodes will include the final macronode.

    Parameters:
    --------------
    H (xgi.Hypergraph) : hypergraph containing the nodes to be merged.

    nodes (list) : list containing the IDs of the nodes to be merged.
    --------------
    
    Returns (xgi.Hypergraph): the hypergraph with the merged nodes.
    
    Note: the label of the new macronode will be the label of the first node in 'nodes',
    while the other labels will be deleted. Apart from that, no other relabeling is performed.
    """
    macronode = nodes[0]
    old_nodes = nodes[1:]
    H_r = H.copy()
    id_to_members = H_r.edges.members(dtype=dict)
    e_ids = list(id_to_members.keys())
    e_members = list(id_to_members.values())
    # extract edges containing nodes to be merged
    to_rewire = set()
    for n in old_nodes:
        for edge in xgi.edge_neighborhood(H_r, n, include_self=True):
            to_rewire.add( e_ids[e_members.index(edge)] )

    # redirect edges towards the macronode
    for e in to_rewire:
        H_r.add_node_to_edge(e, macronode)
    # remove old nodes that has been merged and useless edges
    H_r.remove_nodes_from(old_nodes)
    H_r.merge_duplicate_edges()
    to_remove = [e for e in H_r.edges if len(H_r.edges.members(e))<2]
    H_r.remove_edges_from(to_remove)
    
    return H_r




def renormalize_structure(H, L, tau):
    """""
    Perform the Laplacian renormalization of a hypergraph for a given diffusion time 'tau'.

    Parameters:
    --------------
    H (xgi.Hypergraph or networkx.Graph) : hypergraph (or network) to be renormalized.

    L (np.array or scipy.sparse) : NxN Laplacian associated to H, where N is the number of
                                   nodes in H.
                    
    tau (float) : renormalization parameter, a.k.a. diffusion time.
    --------------
    
    Returns (xgi.Hypergraph or networkx.Graph, dict): the coarse-grained hypergraph and a dictionary containing the
                                    nodes mapping {macronode: old_nodes}, where 'macronode' is a
                                    node in the renormalized hypergraph and 'old_nodes' are the
                                    nodes of the previous hypergraph that have been merged into it.

    Note: This function works only with CONNECTED hypergraphs/networks.
    """""
    
    if isinstance(H, nx.Graph):
        edges = list(H.edges)
        H1 = xgi.Hypergraph(edges)
    else:
        H1 = H.copy()
    
    N = H1.num_nodes
    if isinstance(L, csr_array):
        L1 = L.todense()
    else:
        L1 = L
    num = expm((-tau*L1))
    den = np.trace(num)
    rho = num/den
    adj2 = np.zeros((N,N))
    for i in range(N):
        for j in range(N):
            if rho[i][j]>=rho[j][j] or rho[i][j]>=rho[i][i]:
                adj2[i][j]=1
    # Meta-graph
    G = nx.from_numpy_array(adj2)
    # Merge nodes
    H_r = H1.copy()
    nodes_mapping = dict()
    for macronode in nx.connected_components(G):
        macronode = sorted(macronode)
        nodes_mapping[macronode[0]] = macronode
        if len(macronode)>1:
            H_r = merge_nodes(H_r, macronode)
    
    if isinstance(H, nx.Graph):
        H_r = xgi.to_graph(H_r)

    return H_r, nodes_mapping




def majority_vote(X):
    """
    Majority rule for merging an arbitrary number of time series.

    Parameters:
    --------------
    X (np.array) : an NxM  matrix with binary entries, where N is the number of variables and
                   M is the number of time-steps. 
    --------------
    
    Returns (np.array): The array of merged time series, each of the M entries being the 
                        column-wise majority vote of X.
    
    Note: if the two values have equal number of occurences (no majority), then a random 
          one between them is returned.
    """
    
    M = X.shape[1]
    result_list = []
    
    for i in range(M):
        
        counts = Counter(X[:,i])
        ranking = counts.most_common(2)
        
        # If we have a tie, a random value is chosen
        if len(ranking)>1 and ranking[0][1]==ranking[1][1]:
            winner = random.choice( [ranking[0][0], ranking[1][0]] )
        else:
            winner = ranking[0][0]            
        result_list.append(winner)
        
    return np.array(result_list)   




def renormalize_dynamics(H, L, TS, tau, aggr_rule='majority', node_mapping=None):
    """
    Perform the joint renormalization of a hypergraph and its nodes' time series,
    according to the Laplacian renormalization scheme.
    The signal on macronodes is derived by a coarse-graining of the micronodes signals.

    Parameters:
    --------------
    H (xgi.Hypergraph or networkx.Graph) : hypergraph/network to be renormalized.

    L (np.array or scipy.sparse) : NxN Laplacian associated to H, where N is the number of
                                   nodes in H.

    TS (dict) : dictionary where keys are the labels of nodes and values are the
                corresponding time series.
                    
    tau (float) : renormalization parameter.
    
    aggr_rule (string) : aggregation rule for merging the time series. Possible choices
                         are: 'avg' - the coarse-grained signal on the supernode 
                         is the average of the signals of the underlying nodes; 
                         'majority' (default) - the macrosignal is given by the majority 
                         vote among micronodes (for binary variables only).
                         
    node_mapping (dict) : dictionary mapping nodes in the original netowrk to macronodes
                          in the renormalized one. If provided, the function returns only 
                          the renormalized time series.
    --------------
    
    Returns (xgi.Hypergraph or networkx.Graph, dict, dict): 
            the coarse-grained hypergraph; the coarse-grained time-series;
            the mapping between micro- and macro-nodes, where keys are macronodes'
            labels and the values are labels of micronodes that have been merged 
            into that macronode.
    
    Note on majority vote: if the two values have equal number of votes, the winner will be 
    randomly selected between them.
    
    Note: This function works only with CONNECTED hypergraphs/networks.
    """

    TS_r = dict()
    
    if node_mapping==None:
        H_r, mapping = renormalize_structure (H, L, tau)

    else:
        mapping = node_mapping.copy()
    
    for new_n, old_ns in mapping.items():
        # If a node is not merged just copy its time series
        if len(old_ns)==1:
            TS_r[new_n] = TS[new_n]
        # Contract time series of multiple nodes
        else:
            ts_to_merge = np.array([TS[i] for i in old_ns])
            if aggr_rule=='avg':
                TS_r[new_n] = np.average(ts_to_merge, axis=0)
            elif aggr_rule=='majority':
                TS_r[new_n] = majority_vote(ts_to_merge) 

    if node_mapping is None:
        return H_r, TS_r, mapping
    else:
        return TS_r




def spectral_gap_emp(G, Q):
    """
    Compute the spectral gap of an SBM network with Q communities of equal size.
    It is defined as the difference between the Q+1-th eigenvalue and the Qth one of the Laplacian L=D-A.
    """
    evals = sorted( nx.laplacian_spectrum(G))
    return (evals[Q] - evals[Q-1])


def spectral_gap_th(N, Q, E_p_in, mu_p_out):
    """
    Compute the expected spectral gap of an SBM network with Q communities of equal size,
    which can be computed analytically (with some approximations).

    Parameters:
    ------------
    N - number of nodes
    Q - number of communities (of equal size)
    E_p_in - if >1, it is interpreted as the expected number of edges (E);
            otherwise, it is interpreted as the probability of connecting nodes within a community (p_in)
    mu_p_out - if E>1, mu_p_out is interpreted as the mixing parameter (mu=p_out/p_in);
            otherwise, it is interpreted as the probability of connecting nodes within a community (p_out).
    """
    if E_p_in>1:
        sg = ( ( 2*E_p_in*(1-mu_p_out) ) / ( N - Q + mu_p_out*N*(Q-1) ) )  -  2 * np.sqrt(2*E_p_in/N)
    else:
        n = N/Q
        d = (n-1) * E_p_in + (N-n) * mu_p_out
        sg = n * (E_p_in-mu_p_out)  -  2 * np.sqrt(d)
        
    return max(sg,0.)
        





###--- ALTERNATIVE RENORMALIZATION APPROACHES ---###




def phenom_renorm(TS_d, cf=np.cov, tdmi_func=None, aggr_rule='majority'):
    """
    Perform one step if the phenomenological renormalization,
    as described in https://arxiv.org/pdf/1809.08461.

    Parameters:
    ------------
    TS_d (dict):
            Dictionry of time seires, keyed y nodes' IDs.
    
    cf (function):
            Function to compute the correlation betwenn variables.
            By default the covariance matrix is used.
            If provided, the function must take only a np.array of shape
            NxT (as TS) as input and return a np.array of shape (NxN).

    aggr_rule (string) : 
            aggregation rule for merging the time series. Possible choices
            are: 'avg' - the coarse-grained signal is the average of the 
            input signals; 'majority' (default) - the output is given by 
            the time-wise majority vote between inputs (for binary variables only).

    Returns:
    ---------
    TS (dict):
            Dictionary containing the new time series, keyed by the
            IDs of the new nodes.

    mapping (dict):
            Dictionary containing the mapping from the new (keys) to 
            the old (values) IDs of the time seires.

    Note on majority vote: if the two values have equal number of votes, 
    the winner will be randomly selected between them.
    """
    # chek that keys correspond to indexes of the correlaton matrix
    N = len(TS_d)
    map_no = {new: old for new,old in enumerate(sorted(TS_d.keys()))}
    TS = np.array( [TS_d[map_no[n]] for n in range(N)] )
    if tdmi_func is not None:
        cov = cf(TS, tdmi_func)
    else:
        cov = cf(TS)
    # remove diagonal
    for i in range(cov.shape[0]):
        cov[i][i] = 0
    TS_new = dict()
    mapping = dict()
    ind_used = []
    
    for k in range(int(N/2)):
        mx = np.max(cov)
        i,j = sorted(np.where(cov == mx)[0])[:2]
        mapping[i] = [map_no[i], map_no[j]]
        ts_to_merge = np.array([ TS[i], TS[j] ])
        if aggr_rule=='avg':
                TS_new[i]  = np.average(ts_to_merge, axis=0)
        elif aggr_rule=='majority':
            TS_new[i] = majority_vote(ts_to_merge)
        # set to -2 the cov of previous variables
        # so they will not be considered again
        cov[i,:] = -2
        cov[j,:] = -2
        cov[:,i] = -2
        cov[:,j] = -2
        ind_used.append(i)
        ind_used.append(j)

    # fix for odd N
    if N%2:
        n_left = set(range(N)) - set(ind_used)
        n_left = list(n_left)[0]
        TS_new[n_left] = TS_d[map_no[n_left]]
        mapping[n_left] = [map_no[n_left]]
        
    return TS_new, mapping






def correlation_based_renorm(TS, corr_matrix, thr, rule='majority'):
    """
    Perform a coarse graining of a set of time series by merging
    them together. Time series are merged if their correlation 
    is greater than the threshold 'thr'.
    
    Parameters:
    -----------
    TS (dict): 
            time series keyd by elements IDs.

    corr_matrix (np.array):
            correlation matrix to use.

    thr (loat): 
            thresholds for the merging process. Time series
            correlated more than `thr` are merged together.

    rule (string): 
            rule for aggregating the time series. Can be either
            'majority' for majority vote (binary variables) or
            'avg' for average (real-valued variables).

    Returns:
    ---------
    (dict), (dict): (i) coarse grained time series, keyed by new IDs; 
                    (ii) dictionary mapping the list of old time series 
                    IDs merged together (values) into the new IDs (keys).
    """

    TS_new = dict()
    mapping = dict()
    keys = sorted(TS.keys())
    TS_arr = np.array([TS[i] for i in keys])
    # build metagraph
    A = np.where(corr_matrix>thr, 1, 0)
    for i in range(A.shape[0]):
        A[i,i] = 0
    G = nx.from_numpy_array(A)
    for idxs in nx.connected_components(G):
        idxs = list(idxs)
        if len(idxs)==1:
            TS_new[keys[idxs[0]]] = TS[keys[idxs[0]]]
            mapping[idxs[0]] = [keys[idxs[0]]]
        else:
            mapping[idxs[0]] = [keys[i] for i in idxs]
            to_merge = np.array([TS_arr[i] for i in idxs])
            if rule=='avg':
                TS_new[keys[idxs[0]]] = np.average(to_merge, axis=0)
            elif rule=='majority':
                TS_new[keys[idxs[0]]] = majority_vote(to_merge)

    return TS_new, mapping
