import xgi
import networkx as nx
import numpy as np
import random
from tqdm import tqdm
from collections import Counter
from scipy.linalg import expm
from scipy.sparse._csr import csr_array
from collections import defaultdict

from metrics import tdmi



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




def renormalize_structure (H, L, tau):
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
            if ((rho[i][j]>=rho[j][j]) or (rho[i][j]>=rho[i][i])):
                adj2[i][j]=1
    # Meta-graph
    G = nx.from_numpy_array(adj2)
    # Merge nodes
    H_r = H1.copy()
    nodes_mapping = dict()
    for macronode in nx.connected_components(G):
        macronode = list(macronode)
        if len(macronode)>1:
            H_r = merge_nodes(H_r, macronode)
        nodes_mapping[macronode[0]] = macronode
    
    if isinstance(H, nx.Graph):
        H_r = xgi.to_graph(H_r)

    return H_r, nodes_mapping




def majority_vote (X):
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




def renormalize_dynamics (H, L, TS, tau, aggr_rule='majority'):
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
    --------------
    
    Returns (xgi.Hypergraph or networkx.Graph, dict): the coarse-grained hypergraph and the 
                                    coarse-grained time-series.
    
    Note on majority vote: if the two values have equal number of votes, the winner will be 
    randomly selected between them.
    Note: This function works only with CONNECTED hypergraphs/networks.
    """

    TS_r = dict()
    H_r, mapping = renormalize_structure (H, L, tau)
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
    
    return H_r, TS_r



def tdmi_matrix(TS, method='binning', delay=1, base=2):
    """
    Compute the matrix X where the entry (i,j) is the time-delayed mutual
    information between the time series i and j: 
    X_ij = I [ (i_t, j_t); (i_t+d, j_t+d) ] , where d is the time delay.
    The diagonal of X is left empty.

    Prameters:
    ----------
    TS (array-like): the set of time series, of shape (n_elements, n_timepoints).

    method (str): the method for computing the tdmi. 'binning' (default) is for
                binary variables; in this case the time series are merged according
                to a majority rule. Use 'gc' for real-valued variables (see HOI
                documentation) in which case the resulting time series is the average
                of the parent ones.

    delay (int): the delay for the time-delayed mutual information (default=1).

    base: the logarithmic base for computing the entropies (default=2).

    Returns:
    ---------
    (np.array): the TDMI matrix of shape (n_elements, n_elements).
    """

    TS = np.asarray(TS)
    N, T = TS.shape
    
    TDMI = np.zeros((N,N))
    for i in tqdm(range(N-1)):
        for j in range(i+1,N):
            x = np.vstack((TS[i],TS[j]))
            TDMI[i][j] = tdmi(x, method=method, base=base, delay=delay)
            TDMI[j][i] = TDMI[i][j]

    return TDMI



def tdmi2_renorm(TS, TDMI, thr, rule='majority'):
    """
    Perform a coarse graining of a set of binary time series by merging
    them together. Time series are merged together if the time-delayed
    mutual information (TDMI) between them is greater than a threshold
    `thr`. tdmi = I [ (x_t, y_t); (x_d+1, y_t+d) ] where `d` is the delay
    (see tdmi_matrix function).
    
    Parameters:
    -----------
    TS (array-like): the set of time series, of shape (n_elements, n_timepoints).

    thr (loat): thresholds for the merging process (should be between 0 and
                1 in case of binary time series). The time series with a tdmi
                greater than `thr` are merged together.

    TDMI (np.array): matrix of time-delayed mutual information, of the form returned
                    by the tdmi_matrix function.

    Returns:
    ---------
    (np.array): the set of coarse grained time series, of shape (N', n_timepoints).
    """

    TS_new = []
    # build a meta-graph as in LRG
    adj = np.where(TDMI>thr, 1, 0)
    G = nx.from_numpy_array(adj)
    for idxs in nx.connected_components(G):
        idxs = list(idxs)
        if len(idxs)==1:
            TS_new.append(TS[idxs[0]])
        else:
            to_merge = np.array([TS[i] for i in idxs])
            if rule=='avg':
                TS_new.append( np.average(to_merge) )
            elif rule=='majority':
                TS_new.append( majority_vote(to_merge) )        
    
    TS_new = np.asarray(TS_new)

    return TS_new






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
