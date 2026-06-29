import xgi
import networkx as nx
import numpy as np
import random
from itertools import combinations
from collections import Counter
from scipy.linalg import expm
from scipy.sparse._csr import csr_array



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
        if nx.is_weighted(H):
            G_r, nodes_mapping = renormalize_structure_weighted(H, L, tau)
            return G_r, nodes_mapping
        else:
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
                         is the average of the signals of the underlying nodes; 'sum' - 
                         the coarse-grained signal is the sum of the microscopic ones;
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
        if isinstance(H, nx.Graph) and nx.is_weighted(H):
            H_r, mapping = renormalize_structure_weighted(H, L, tau)
        else:
            H_r, mapping = renormalize_structure(H, L, tau)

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
            elif aggr_rule=='sum':
                TS_r[new_n] = np.sum(ts_to_merge, axis=0)
            elif aggr_rule[:3]=='thr':
                ts_sum = np.sum(ts_to_merge, axis=0)
                thr = int(aggr_rule[-1])
                TS_r[new_n] = np.where(ts_sum>=thr, 1, 0)

    if node_mapping is None:
        return H_r, TS_r, mapping
    else:
        return TS_r

        




def phenom_renorm(TS_d, tdmi_func, aggr_rule='majority', base=2, delay=1):
    """
    Perform one step of the phenomenological renormalization,
    as described in https://arxiv.org/pdf/1809.08461.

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





### --- RENORMALIZATION OF WEIGHTED NETWORKS --- ###



def renormalize_structure_weighted(G, L, tau):
    """
    Perform the Laplacian renormalization of a weighted network for a given diffusion time tau.
    The weight of a renormalized edge between macronodes n1 and n2 is the sum of the edge weights 
    between any pair of micronodes i,j such that i is in n1 and j is in n2.

    Parameters
    ----------
    G : networkx.Graph
        Weighted network.

    L : np.array or scipy.sparse
        NxN Laplacian associated to G.

    tau : float
        Renormalization parameter (diffusion time).

    Returns
    -------
    G_r : networkx.Graph
        Renormalized weighted network.

    nodes_mapping : dict
        Dictionary {macronode: old_nodes}, where old_nodes are the nodes
        merged into the macronode.

    Note: This function works only with CONNECTED networks.
    """

    N = G.number_of_nodes()

    if isinstance(L, csr_array):
        L1 = L.todense()
    else:
        L1 = L

    num = expm(-tau * L1)
    den = np.trace(num)
    rho = num / den

    adj2 = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            if rho[i][j] >= rho[j][j] or rho[i][j] >= rho[i][i]:
                adj2[i][j] = 1

    # Meta-graph
    G_meta = nx.from_numpy_array(adj2)
    
    # Build partition
    nodes_mapping = dict()
    node_to_macro = dict()

    for macronode in nx.connected_components(G_meta):

        macronode = sorted(macronode)
        nodes_mapping[macronode[0]] = macronode

        for node in macronode:
            node_to_macro[node] = macronode[0]

    # Build coarse-grained weighted graph
    G_r = nx.Graph()

    # Add macronodes
    G_r.add_nodes_from(nodes_mapping.keys())

    # Sum weights between macronodes
    coarse_weights = dict()

    for u, v, data in G.edges(data=True):

        mu = node_to_macro[u]
        mv = node_to_macro[v]

        # Internal edges disappear
        if mu == mv:
            continue

        edge = tuple(sorted((mu, mv)))

        w = data.get("weight", 1.0)

        if edge not in coarse_weights:
            coarse_weights[edge] = 0.0

        coarse_weights[edge] += w

    # Create renormalized edges
    for (u, v), w in coarse_weights.items():
        G_r.add_edge(u, v, weight=w)

    return G_r, nodes_mapping
