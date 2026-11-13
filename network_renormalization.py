import numpy as np
import networkx as nx
import xgi
from random import shuffle, choice
from itertools import combinations
from collections import Counter
from scipy.sparse import csr_array
from scipy.linalg import expm
from scipy.signal import find_peaks
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from tqdm import tqdm
from multiprocess import Pool




def compute_heat(L, tau_space):
    """
    C(tau) = tau^2 * Var_rho(lambda), following the LRG thermodynamic
    definition (Villegas et al. 2023), computed directly from L's
    eigenvalues rather than by finite-differencing log Z(tau).

    Parameters:
    --------------
    L (np.array or scipy.sparse) : NxN Laplacian matrix associated to the network/hypergraph, 
                                   where N is the number of nodes.
    tau_space (list) : list of tau values
    --------------
    
    Returns (np.array): the specific heat curve.
    """
    L1 = L.todense() if isinstance(L, csr_array) else L
    L1 = np.asarray(L1)
    evals = np.linalg.eigvalsh(L1)
    evals = np.clip(evals, 0, None)  # guard tiny negative noise on the zero mode

    C = np.zeros(len(tau_space))
    for k, tau in enumerate(tau_space):
        logw = -tau * evals
        logw -= logw.max()  # numerically stable softmax
        w = np.exp(logw)
        Z = w.sum()
        p = w / Z
        mean_l = np.sum(p * evals)
        mean_l2 = np.sum(p * evals ** 2)
        C[k] = (tau ** 2) * (mean_l2 - mean_l ** 2)
    return C




# ---------------------------------------------------------------------------
# Communication distance renormalization (CDR)
# ---------------------------------------------------------------------------



def find_tau_star(L, tau_space=np.logspace(-2., 2., 200), prominence_frac=0.01):
    """tau* = first significant peak of the specific heat, in increasing-tau order."""
    
    C = compute_heat(L, tau_space)
    prom = (C.max() - C.min()) * prominence_frac
    peaks, _ = find_peaks(C, prominence=prom)
    peak_idx = peaks[0] if len(peaks) else int(np.argmax(C))
    
    return tau_space[peak_idx], C, peak_idx



def communicability_distance(N, L, tau):
    """D_ij(tau) = 1 / K_ij(tau), K = e^{-tau L}, symmetrized and overflow-guarded."""
    
    L1 = L.todense() if isinstance(L, csr_array) else L
    L1 = np.asarray(L1)
    K = expm(-tau * L1)
    K = (K + K.T) / 2
    # avoid numerical overflow
    eps = np.finfo(float).tiny
    D = 1.0 / np.maximum(K, eps)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    
    return D



def partition_at_n_clusters(N, LM, n_clusters):
    """Cut a (shared) dendrogram LM at a given number of clusters."""
    
    if n_clusters >= N:
        nodes_mapping = {i: [i] for i in range(N)}
        node_to_macro = {i: i for i in range(N)}
        return nodes_mapping, node_to_macro
    if n_clusters <= 1:
        all_nodes = sorted(range(N))
        nodes_mapping = {all_nodes[0]: all_nodes}
        node_to_macro = {node: all_nodes[0] for node in all_nodes}
        return nodes_mapping, node_to_macro

    labels = hierarchy.cut_tree(LM, n_clusters=n_clusters).ravel()
    nodes_mapping = dict()
    node_to_macro = dict()
    macronodes_list = [sorted(np.where(labels == clst)[0]) for clst in set(labels)]
    for macronode in macronodes_list:
        macronode = sorted(macronode)
        nodes_mapping[macronode[0]] = macronode
        for node in macronode:
            node_to_macro[node] = macronode[0]

    return nodes_mapping, node_to_macro


    
def build_coarse_graph(G, nodes_mapping, node_to_macro):
    is_weighted = nx.is_weighted(G)
    G_r = nx.Graph()
    G_r.add_nodes_from(nodes_mapping.keys())
    coarse_weights = dict()
    for u, v, data in G.edges(data=True):
        mu = node_to_macro[u]
        mv = node_to_macro[v]
        if mu == mv:
            continue
        edge = (mu, mv) if mu < mv else (mv, mu)
        w = data.get("weight", 1.0) if is_weighted else 1.0
        coarse_weights[edge] = coarse_weights.get(edge, 0.0) + w
    if is_weighted:
        for (u, v), w in coarse_weights.items():
            G_r.add_edge(u, v, weight=w)
    else:
        G_r.add_edges_from(coarse_weights.keys())
    return G_r, nodes_mapping



def communication_distance_renorm(G, L, tau=None):
    """
    Build a dendrogram from the communicability distance at given tau;
    span the dendrogram at every possible cut (n = N...1) to get a hierarchy of partitions.

    Returns
    -------
    D : the communicability distance matrix at tau.
    LM : the linkage matrix (dendrogram).
    G_list, mapping_list : the flow of renormalized graphs and the nodes' mapping.
    """

    if tau is None:
        tau = 1. / max( nx.laplacian_spectrum(G) )
    N = len(G.nodes)
    D = communicability_distance(N, L, tau)
    LM = hierarchy.linkage(squareform(D), method="average")

    n_clusters_range = np.arange(N, 0, -1)
    G_list, mapping_list = [], []
    for n_clusters in n_clusters_range:
        nodes_mapping, node_to_macro = partition_at_n_clusters(N, LM, n_clusters)
        if isinstance(G, nx.Graph):
            g, mapping = build_coarse_graph(G, nodes_mapping, node_to_macro)
        else:
            # for hypergraphs we can reuse the same function as for LRG passing the CRD-based node mapping
            g, mapping = laplacian_renorm_hypergraph(G, L=None, tau=None, nodes_mapping=nodes_mapping)
        G_list.append(g)
        mapping_list.append(mapping)


    return D, LM, G_list, mapping_list




# ---------------------------------------------------------------------------
# Laplacian renormalization (LRG)
# ---------------------------------------------------------------------------



def macronode_partition(N, L, tau):
    """
    Shared step: diffuse the Laplacian, build the node-similarity matrix,
    and partition nodes into macronodes via connected components.

    Returns
    -------
    nodes_mapping : dict {macronode_id: [old_node_ids]}
    node_to_macro : dict {old_node_id: macronode_id}
    """
    L1 = L.todense() if isinstance(L, csr_array) else L

    num = expm(-tau * L1)
    den = np.trace(num)
    rho = np.asarray(num / den)

    diag = np.diagonal(rho)
    # vectorized version of double loop over rho[i,j]
    adj2 = (rho >= diag[np.newaxis, :]) | (rho >= diag[:, np.newaxis])
    adj2 = adj2.astype(float)

    G_meta = nx.from_numpy_array(adj2)

    nodes_mapping = dict()
    node_to_macro = dict()
    for macronode in nx.connected_components(G_meta):
        macronode = sorted(macronode)
        nodes_mapping[macronode[0]] = macronode
        for node in macronode:
            node_to_macro[node] = macronode[0]

    return nodes_mapping, node_to_macro



def laplacian_renorm_graph(G, L, tau):
    """
    Coarse-graining for networkx.Graph, weighted or unweighted.
    Renormalized edge weight = sum of micro-edge weights between the
    two macronodes (unweighted edges are treated as weight 1.0).
    """
    N = G.number_of_nodes()
    nodes_mapping, node_to_macro = macronode_partition(N, L, tau)

    is_weighted = nx.is_weighted(G)

    G_r = nx.Graph()
    G_r.add_nodes_from(nodes_mapping.keys())

    coarse_weights = dict()
    for u, v, data in G.edges(data=True):
        mu = node_to_macro[u]
        mv = node_to_macro[v]
        if mu == mv:
            continue  # internal edges disappear
        edge = (mu, mv) if mu < mv else (mv, mu)
        w = data.get("weight", 1.0) if is_weighted else 1.0
        coarse_weights[edge] = coarse_weights.get(edge, 0.0) + w

    if is_weighted:
        for (u, v), w in coarse_weights.items():
            G_r.add_edge(u, v, weight=w)
    else:
        G_r.add_edges_from(coarse_weights.keys())

    return G_r, nodes_mapping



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

    

def laplacian_renorm_hypergraph(H, L, tau, nodes_mapping=None):
    """
    Coarse-graining for xgi.Hypergraph. Hyperedges of arbitrary size can't
    be summed pairwise like simple-graph edges, so this keeps the original
    merge_nodes-based approach.
    """
    if nodes_mapping is None:
        N = H.num_nodes
        nodes_mapping, _ = macronode_partition(N, L, tau)

    H_r = H.copy()
    for macronode in nodes_mapping.values():
        if len(macronode) > 1:
            H_r = merge_nodes(H_r, macronode)

    return H_r, nodes_mapping



def laplacian_renorm(H, L, tau):
    """
    Perform the Laplacian renormalization (LRG) of a hypergraph or network for a
    given diffusion time 'tau'. Handles xgi.Hypergraph, unweighted
    networkx.Graph, and weighted networkx.Graph.

    Parameters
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

    IMPORTANT NOTE: nodes must be labeled as ascending integeres: 1,2,...,N.
    """
    if isinstance(H, nx.Graph):
        return laplacian_renorm_graph(H, L, tau)
    else:
        return laplacian_renorm_hypergraph(H, L, tau)

        


# ---------------------------------------------------------------------------
# Phenomenological renormalization (PR)
# ---------------------------------------------------------------------------



def phenomenological_renorm(TS_d, tdmi_func, aggr_rule='majority', base=2, delay=1):
    """
    Perform one step of the phenomenological renormalization, 
    as described in https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.123.178103.

    Parameters:
    ------------
    TS_d (dict):
            Dictionry of time seires, keyed y nodes' IDs.

    tdmi_func (function):
            function to compute time-delayed mutual information between
            pairs of variables. It is used to build the correlation matrix.

    aggr_rule (string):
            aggregation rule for merging the time series. Possible choices
            are: 'avg' - the coarse-grained signal is the average of the 
            input signals; 'majority' (default) - the output is given by 
            the majority vote between inputs (for binary variables only).

    base:
            base of the logarithm for computing tdmi (default is 2).

    delay (int):
            time-lag for tdmi (default is 1).

    Returns:
    ---------
    TS (dict):
            Dictionary containing the new time series, keyed by the
            IDs of the new nodes.

    mapping (dict):
            Dictionary containing the mapping from the new (keys) to 
            the old (values) IDs of the time seires.
    """
    # make sorted keys correspond to indexes of the correlaton matrix
    N = len(TS_d)
    map_no = {new: old for new,old in enumerate(sorted(TS_d.keys()))}
    TS = np.array( [TS_d[map_no[n]] for n in range(N)] )
    
    # compute correlation matrix (TDMI)
    TDMI = np.zeros((N,N))
    for i,j in combinations(range(N),2):
        x = tdmi_func(TS[i], TS[j], base=base, delay=delay)
        y = tdmi_func(TS[j], TS[i], base=base, delay=delay)
        TDMI[i,j] = x
        TDMI[j,i] = y
        
    TS_new = dict()
    mapping = dict()
    ind_used = []
    
    for k in range(int(N/2)):
        mx = np.max(TDMI)
        max_idxs = np.where(TDMI==mx)
        i,j = max_idxs[0][0], max_idxs[1][0]
        mapping[i] = [map_no[i], map_no[j]]
        ts_to_merge = np.array( [TS[i], TS[j]] )
        if aggr_rule=='avg':
                TS_new[i]  = np.average(ts_to_merge, axis=0)
        elif aggr_rule=='majority':
            TS_new[i] = majority_vote(ts_to_merge)
        # to avoid reconsidering same variables
        TDMI[i,:] = -200
        TDMI[j,:] = -200
        TDMI[:,i] = -200
        TDMI[:,j] = -200
        ind_used.append(i)
        ind_used.append(j)

    # fix for N odd
    if N%2:
        n_left = list( set(range(N)) - set(ind_used) )[0]
        TS_new[n_left] = TS_d[map_no[n_left]]
        mapping[n_left] = [map_no[n_left]]
        
    return TS_new, mapping




# ---------------------------------------------------------------------------
# Coarse-graining of dynamics
# ---------------------------------------------------------------------------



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
            winner = choice( [ranking[0][0], ranking[1][0]] )
        else:
            winner = ranking[0][0]            
        result_list.append(winner)
        
    return np.array(result_list)
    


def renormalize_dynamics(TS, node_mapping, aggr_rule='majority'):
    """
    Perform the joint renormalization of a hypergraph and its nodes' time series,
    according to the Laplacian renormalization scheme.
    The signal on macronodes is derived by a coarse-graining of the micronodes signals.

    Parameters:
    --------------
    TS (dict) : dictionary where keys are the labels of nodes and values are the
                corresponding time series.
                         
    node_mapping (dict) : dictionary mapping nodes in the original network (values) to macronodes
                          in the renormalized one (keys).

    aggr_rule (string) : aggregation rule for merging the time series. Possible choices
                     are: 'avg' - the coarse-grained signal on the supernode 
                     is the average of the signals of the underlying nodes; 'sum' - 
                     the coarse-grained signal is the sum of the microscopic ones;
                     'majority' (default) - the macrosignal is given by the majority 
                     vote among micronodes (for binary variables only).
    --------------
    
    Returns (dict): The coarse-grained time-series
    
    Note on majority vote: if the two values have equal number of votes, the winner will be 
    randomly selected between them.
    """

    TS_r = dict()
    
    for new_n, old_ns in node_mapping.items():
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
            elif aggr_rule=='sum':
                TS_r[new_n] = np.sum(ts_to_merge, axis=0)
            ## threshold rule
            elif aggr_rule[:3]=='thr':
                ts_sum = np.sum(ts_to_merge, axis=0)
                thr = int(aggr_rule[-1])
                TS_r[new_n] = np.where(ts_sum>=thr, 1, 0)

    return TS_r
