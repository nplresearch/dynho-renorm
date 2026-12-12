import numpy as np
import networkx as nx
import xgi
from math import sqrt
from scipy.stats import hypergeom
import random
from multiprocess import Pool
from tqdm import tqdm

from network_renormalization import laplacian_renorm, renormalize_dynamics, communication_distance_renorm
from information_theory import dyn_o_info_tot



# ---------------------------------------------------------------------------
# Measures of predictability, reconstructability, and emergent information across coarse-graining
# ---------------------------------------------------------------------------


def get_results_emergence(G, L, TS, ag_rule, tdmi, renorm_type='CDR', tau=None, compute_reconstruction=True):
    """
    Function to compute main quantities for predictability, reconstruction, 
    and emergence across coarse-graining: node tdmi, Jaccard similarity,
    causal decoupling, and downward causation.
    - G, L, TS = network/hypergraph, Laplacian, time series dictionay keyed by nodes' IDs;
    - ag_rule = one of: 'majority', 'avg', 'sum';
    - tdmi = time-delayed mutual information function;
    - renorm_type = either 'CDR' for communication distance renormalization or 'LRG' for Laplacian renormalizatio group;
    - tau = float if renorm_type=='CDR'; list if renorm_type=='LRG';
    if tau=None and renorm_type='CDR', tau is set to 1 / (maximum eigenvalue of L);
    - compute_reconstruction = whether to reconstruct or not a graph from TS.

    IMPORTANT NOTE: nodes' labels in G must be ascending integers 1,...,N.
    """

    tdmi_lists, CD_lists, DC_lists = [], [], []
    tdmi_lists_null, CD_lists_null, DC_lists_null = [], [], []
    jac, jac_rand = [], []
    jac3, jac3_rand = [], []
    dOi_lists_hor, dOi_lists_clq, dOi_lists_ran = [], [], []
    # auxiliary dictionaries to store results from previous renorm step,
    # to avoid multiple computations of same tdmi, CD, DC, dOi.
    tdmi_prev, CD_prev, DC_prev = dict(), dict(), dict()
    tdmi_prev_null, CD_prev_null, DC_prev_null = dict(), dict(), dict()
    tdmi_pairs_prev = dict()
    dOi_prev = dict()
    nm_prev = dict()
    
    # randomize node/time series correspondence
    random.seed(42)
    ns_rand = list(TS.keys())
    random.shuffle(ns_rand)
    TS_null = {n: TS[nr] for n,nr in zip(TS.keys(), ns_rand)}

    if renorm_type=='CDR':
        if tau is None:
            if isinstance(G, nx.Graph):
                tau = 1. / max( nx.laplacian_spectrum(G) )
            else:   # for XGI hypergraphs
                tau = 1. / max( np.linalg.eigh(L)[0] )
        D, LM, G_list, mapping_list = communication_distance_renorm(G, L, tau=tau)

    elif renorm_type=='LRG':
        G_list, mapping_list = [], []
        _nm_ = dict()
        for t in tau:
            gr, nm = laplacian_renorm(G, L, t)
            if nm != _nm_:
                G_list.append(gr)
                mapping_list.append(nm)
            if len(nm)==1:
                break
            _nm_ = nm.copy()

    
    for G_new,nodes_mapping in tqdm(zip(G_list, mapping_list)):

        N_new = len(nodes_mapping)
        # coarse-grain dynamics
        TS_new = renormalize_dynamics(TS, nodes_mapping, ag_rule)
        tdmi_dict = dict()
        CD_dict = dict()
        DC_dict = dict()
        tdmi_pairs = dict()
        dOi_dict = dict()
        # also for null model
        TS_new_null = renormalize_dynamics(TS_null, nodes_mapping, ag_rule)
        tdmi_dict_null = dict()
        CD_dict_null = dict()
        DC_dict_null = dict()
        

        # predictability and emergent properties
    
        for macro_n, micro_ns in nodes_mapping.items():
            # to avoid multiple useless computation
            # copy results for same macronodes from previous iteration
            if macro_n in nm_prev.keys() and nm_prev[macro_n]==micro_ns:
                tdmi_dict[macro_n] = tdmi_prev[macro_n]
                tdmi_dict_null[macro_n] = tdmi_prev_null[macro_n]
                if len(micro_ns)>1:
                    CD_dict[macro_n] = CD_prev[macro_n]
                    DC_dict[macro_n] = DC_prev[macro_n]
                    CD_dict_null[macro_n] = CD_prev_null[macro_n]
                    DC_dict_null[macro_n] = DC_prev_null[macro_n]
            else:
                TS_macro = TS_new[macro_n]
                macro_tdmi = tdmi(TS_macro, TS_macro)
                tdmi_dict[macro_n] = macro_tdmi
                # compute CD and DC only for true macronodes
                if len(micro_ns)>1:
                    TS_micro = [TS[i] for i in micro_ns]
                    tdmi_micro_macro = [tdmi(ts, TS_macro) for ts in TS_micro]
                    cd = ( macro_tdmi - max(tdmi_micro_macro) )
                    CD_dict[macro_n] = cd
                    xx = [ ( tdmi(TS_macro, TS[i]) - max([tdmi(X_j, TS[i]) for X_j in TS_micro]) )
                         for i in micro_ns ]
                    DC_dict[macro_n] = max(xx)
                # also for null model
                TS_macro = TS_new_null[macro_n]
                macro_tdmi = tdmi(TS_macro, TS_macro)
                tdmi_dict_null[macro_n] = macro_tdmi
                # compute CD and DC only for true macronodes
                if len(micro_ns)>1:
                    TS_micro = [TS_null[i] for i in micro_ns]
                    tdmi_micro_macro = [tdmi(ts, TS_macro) for ts in TS_micro]
                    cd = ( macro_tdmi - max(tdmi_micro_macro) )
                    CD_dict_null[macro_n] = cd
                    xx = [ ( tdmi(TS_macro, TS_null[i]) - max([tdmi(X_j, TS_null[i]) for X_j in TS_micro]) )
                         for i in micro_ns ]
                    DC_dict_null[macro_n] = max(xx)
        
        
        # reconstruction
        
        if N_new>1 and compute_reconstruction:
                
            TDMI = np.zeros((N_new,N_new))
            nodes = sorted(TS_new.keys())
            for i in range(N_new-1):
                n1 = nodes[i]
                
                for j in range(i+1,N_new):
                    n2 = nodes[j]
                    # if already computed at previus step just copy values
                    c1 = n1 in nm_prev.keys()
                    c2 = n2 in nm_prev.keys()
                    c3 = set(nm_prev[n1])==set(nodes_mapping[n1]) if c1 else False
                    c4 = set(nm_prev[n2])==set(nodes_mapping[n2]) if c2 else False
                    if c1 and c2 and c3 and c4:
                        x = tdmi_pairs_prev[n1,n2]
                        y = tdmi_pairs_prev[n2,n1]
                    else:
                        x = tdmi(TS_new[n1], TS_new[n2])
                        y = tdmi(TS_new[n2], TS_new[n1])
                        
                    tdmi_pairs[n1,n2] = x
                    tdmi_pairs[n2,n1] = y    
                    TDMI[i,j] = max((x,y))

            E_new = len(G_new.edges) if isinstance(G, nx.Graph) else len(G_new.edges.filterby("size", 2))
            adj_rec = binarize_matrix(TDMI, E_new)
            G_rec = nx.from_numpy_array(adj_rec)
            # match node IDs between original and reconstructed network
            mapping = {i: nodes[i] for i in range(N_new)}
            nx.relabel_nodes(G_rec, mapping, copy=False)
            jac.append( jaccard_similarity(G_new, G_rec) )
            jac_rand.append( expected_random_jaccard(G_new) )


        # for hypergraphs: compute dO_3 and reconstruct triangles
        
        if isinstance(G_new, xgi.Hypergraph) and N_new>4 and compute_reconstruction:
            
            # extract h-or triangles
            
            triangles = [sorted([int(i) for i in e]) for e in G_new.edges.filterby("size", 3).members(dtype=list)]
            # extract 3-cliques
            edges = [sorted([int(i) for i in e]) for e in G_new.edges.filterby("size", 2).members(dtype=list)]
            G_pw = nx.Graph(edges)
            cliques_3 = [tuple(sorted(clq)) for clq in nx.enumerate_all_cliques(G_pw) if len(clq)==3]
            cliques = list( set(cliques_3) - set([tuple(j) for j in triangles]) )
            cliques = [sorted(i) for i in cliques]
            # extract random triplets
            n_tri, n_clq = len(triangles), len(cliques)
            n_ran = max([n_tri, n_clq])
            rand_tri = []
            counter = 0
            max_attempts = 20
            ii = 0
            while ii < n_ran:
                tri = sorted( np.random.choice(list(G_new.nodes), size=3, replace=False) )
                if tri not in triangles and tri not in cliques:
                    rand_tri.append(tri)
                    ii+=1
                    counter = 0
                else:
                    counter +=1
                if counter >= max_attempts:
                    break
                    
            #compute dO-info
            dOi_lists = []
            for tri_type in [triangles, cliques, rand_tri]:
                dOi = []
                for t in tri_type:
                    n1, n2, n3 = t
                    # if already computed at previus step just copy values
                    c1 = n1 in nm_prev.keys()
                    c2 = n2 in nm_prev.keys()
                    c3 = n3 in nm_prev.keys()
                    c4 = set(nm_prev[n1])==set(nodes_mapping[n1]) if c1 else False
                    c5 = set(nm_prev[n2])==set(nodes_mapping[n2]) if c2 else False
                    c6 = set(nm_prev[n3])==set(nodes_mapping[n3]) if c3 else False
                    key = tuple(sorted((n1,n2,n3)))
                    if c1 and c2 and c3 and c4 and c5 and c6 and key in dOi_prev:
                        xx = dOi_prev[key]
                    else:
                        xx = dyn_o_info_tot([TS_new[n1], TS_new[n2], TS_new[n3]])
                    dOi.append(xx)
                    key = tuple(sorted((n1, n2, n3)))
                    dOi_dict[key] = xx
                dOi_lists.append(dOi)                
                
            dOi_lists_hor.append( dOi_lists[0].copy() )
            dOi_lists_clq.append( dOi_lists[1].copy() )
            dOi_lists_ran.append( dOi_lists[2].copy() )
        
            # reconstruction score of triangles across coarse-graining
            # pad lists with large value to stack into a matrix
            dOi_lists[0] += [100] * (n_ran - len(dOi_lists[0]) )
            dOi_lists[1] += [100] * (n_ran - len(dOi_lists[1]) )
            dOi_lists[2] += [100] * (n_ran - len(dOi_lists[2]) )
            DO = np.vstack((dOi_lists[0], dOi_lists[1], dOi_lists[2]))
            # count true positives
            tp = 0
            for it in range(n_tri):
                # find minimum value (most synergistic)
                mn = np.min(DO)
                idxs = np.where(DO==mn)
                i, j = idxs[0][0], idxs[1][0]
                # if it's in the first row, it means that corresponds to a h-or triangle
                if i==0:
                    tp +=1
                DO[i,j] = 100
            j3 = tp / (2 * n_tri - tp)
            jac3.append(j3)
            jac3_rand.append( expected_random_jaccard(G=None, E=n_tri, Em=n_tri+n_clq+n_ran) )

    
        # store results
        tdmi_lists.append( [i for i in tdmi_dict.values()] )
        CD_lists.append( [i for i in CD_dict.values()] )
        DC_lists.append( [i for i in DC_dict.values()] )
        tdmi_lists_null.append( [i for i in tdmi_dict_null.values()] )
        CD_lists_null.append( [i for i in CD_dict_null.values()] )
        DC_lists_null.append( [i for i in DC_dict_null.values()] )

        # store values of previous time step
        nm_prev = nodes_mapping.copy()
        tdmi_prev = tdmi_dict.copy()
        CD_prev = CD_dict.copy()
        DC_prev = DC_dict.copy()
        tdmi_prev_null = tdmi_dict_null.copy()
        CD_prev_null = CD_dict_null.copy()
        DC_prev_null = DC_dict_null.copy()
        tdmi_pairs_prev = tdmi_pairs.copy()
        dOi_prev = dOi_dict.copy()

        
    results = {
        'G_list': G_list,
        'tdmi_lists': tdmi_lists,
        'CD_lists': CD_lists,
        'DC_lists': DC_lists,
        'tdmi_lists_null': tdmi_lists_null,
        'DC_lists_null': DC_lists_null,
        'CD_lists_null': CD_lists_null,
    }

    if compute_reconstruction:
        results['jac'] = jac
        results['jac_rand'] = jac_rand
        if isinstance(G, xgi.Hypergraph):
            results['jac3'] = jac3
            results['jac3_rand'] = jac3_rand
            results['dOi_lists_hor'] = dOi_lists_hor
            results['dOi_lists_clq'] = dOi_lists_clq
            results['dOi_lists_ran'] = dOi_lists_ran
    
    return results



### --- Functions for parallelization --- ###

def _init_worker(TS_, TS_null_, tdmi_fn_):
    global TS_g, TS_null_g, tdmi_g
    TS_g = TS_
    TS_null_g = TS_null_
    tdmi_g = tdmi_fn_

    

def _compute_macro_stats(args):
    macro_n, micro_ns, TS_macro, TS_macro_null = args
    macro_tdmi = tdmi_g(TS_macro, TS_macro)
    macro_tdmi_null = tdmi_g(TS_macro_null, TS_macro_null)
    cd = dc = cd_null = dc_null = None

    if len(micro_ns) > 1:
        TS_micro = [TS_g[i] for i in micro_ns]
        tdmi_micro_macro = [tdmi_g(ts, TS_macro) for ts in TS_micro]
        cd = macro_tdmi - max(tdmi_micro_macro)
        xx = [tdmi_g(TS_macro, TS_g[i]) - max(tdmi_g(Xj, TS_g[i]) for Xj in TS_micro)
              for i in micro_ns]
        dc = max(xx)

        TS_micro_null = [TS_null_g[i] for i in micro_ns]
        tdmi_micro_macro_null = [tdmi_g(ts, TS_macro_null) for ts in TS_micro_null]
        cd_null = macro_tdmi_null - max(tdmi_micro_macro_null)
        xx_null = [tdmi_g(TS_macro_null, TS_null_g[i]) - max(tdmi_g(Xj, TS_null_g[i]) for Xj in TS_micro_null)
                   for i in micro_ns]
        dc_null = max(xx_null)

    return macro_n, macro_tdmi, cd, dc, macro_tdmi_null, cd_null, dc_null



def get_results_emergence_parallelized(G, L, TS, ag_rule, tdmi, renorm_type='CDR', tau=None, n_process=1):
    """
    Custom version of 'get_results_emergence' function for neuronal data, 
    with parallelized computation of causal decoupling and downward causation.
    No reconstruction of the netowrk 'G' from dynamics 'TS' is performed, 
    as 'G' is supposed to be aleady inferred from 'TS'.
    """  
    
    tdmi_lists, CD_lists, DC_lists = [], [], []
    tdmi_lists_null, CD_lists_null, DC_lists_null = [], [], []
    # auxiliary dictionaries to store results from previous iteration,
    # to avoid multiple computations of same tdmi, CD, DC, dOi.
    tdmi_prev, CD_prev, DC_prev = dict(), dict(), dict()
    tdmi_prev_null, CD_prev_null, DC_prev_null = dict(), dict(), dict()
    nm_prev = dict()
    
    # randomize node/time series correspondence
    ns_rand = list(TS.keys())
    random.seed(42)
    random.shuffle(ns_rand)
    TS_null = {n: TS[nr] for n,nr in zip(TS.keys(), ns_rand)}

    if renorm_type=='CDR':
        if tau is None:
            tau = 1. / max( nx.laplacian_spectrum(G) )
        D, LM, G_list, mapping_list = communication_distance_renorm(G, L, tau=tau)

    elif renorm_type=='LRG':
        G_list, mapping_list = [], []
        _nm_ = dict()
        for t in tau:
            gr, nm = laplacian_renorm(G, L, t)
            if nm != _nm_:
                G_list.append(gr)
                mapping_list.append(nm)
            if len(nm)==1:
                break
            _nm_ = nm.copy()

    pool = Pool(processes=n_process, initializer=_init_worker, initargs=(TS, TS_null, tdmi))

    
    for nodes_mapping in tqdm(mapping_list):
        
        N_new = len(nodes_mapping)
        TS_new = renormalize_dynamics(TS, nodes_mapping, ag_rule)
        tdmi_dict = dict()
        CD_dict = dict()
        DC_dict = dict()
        tdmi_pairs = dict()
        # also for null model
        TS_new_null = renormalize_dynamics(TS_null, nodes_mapping, ag_rule)
        tdmi_dict_null = dict()
        CD_dict_null = dict()
        DC_dict_null = dict()
        
        # predictability and emergent properties        

        # separate cached macronodes from ones needing fresh computation
        tasks = []
        for macro_n, micro_ns in nodes_mapping.items():
            # to avoid multiple useless computation
            # copy results for same macronodes from previous iteration
            if macro_n in nm_prev.keys() and nm_prev[macro_n]==micro_ns:
                tdmi_dict[macro_n] = tdmi_prev[macro_n]
                tdmi_dict_null[macro_n] = tdmi_prev_null[macro_n]
                if len(micro_ns)>1:
                    CD_dict[macro_n] = CD_prev[macro_n]
                    DC_dict[macro_n] = DC_prev[macro_n]
                    CD_dict_null[macro_n] = CD_prev_null[macro_n]
                    DC_dict_null[macro_n] = DC_prev_null[macro_n]
            else:
                tasks.append((macro_n, micro_ns, TS_new[macro_n], TS_new_null[macro_n]))
        # parallelize over macronodes
        if tasks:
            for macro_n, macro_tdmi, cd, dc, macro_tdmi_null, cd_null, dc_null in pool.map(_compute_macro_stats, tasks):
                tdmi_dict[macro_n] = macro_tdmi
                tdmi_dict_null[macro_n] = macro_tdmi_null
                if cd is not None:
                    CD_dict[macro_n] = cd
                    DC_dict[macro_n] = dc
                    CD_dict_null[macro_n] = cd_null
                    DC_dict_null[macro_n] = dc_null
                    
    
        # store results
        tdmi_lists.append( [i for i in tdmi_dict.values()] )
        CD_lists.append( [i for i in CD_dict.values()] )
        DC_lists.append( [i for i in DC_dict.values()] )
        tdmi_lists_null.append( [i for i in tdmi_dict_null.values()] )
        CD_lists_null.append( [i for i in CD_dict_null.values()] )
        DC_lists_null.append( [i for i in DC_dict_null.values()] )

        # store values of previous time step
        nm_prev = nodes_mapping.copy()
        tdmi_prev = tdmi_dict.copy()
        CD_prev = CD_dict.copy()
        DC_prev = DC_dict.copy()
        tdmi_prev_null = tdmi_dict_null.copy()
        CD_prev_null = CD_dict_null.copy()
        DC_prev_null = DC_dict_null.copy()

    pool.close()
    pool.join()

    results = {
        'tdmi_lists': tdmi_lists,
        'CD_lists': CD_lists,
        'DC_lists': DC_lists,
        'tdmi_lists_null': tdmi_lists_null,
        'DC_lists_null': DC_lists_null,
        'CD_lists_null': CD_lists_null,
    }
    
    return results







# ---------------------------------------------------------------------------
# Network reconstruction and Jaccard similarity between original and reconstructed network
# ---------------------------------------------------------------------------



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
    


def reconstruct_G_weighted(TS, tdmi_func, base=2, delay=1):
    """
    Reconstruct a weighted network G_rec from time series observation (TS).
    The edge weights are the correlation values computed via the 'tdmi' function.
    """
    nodes = sorted(TS.keys())
    N = len(nodes)
    TDMI = np.zeros((N,N))
    
    for i in range(N-1):
        n1 = nodes[i]
        for j in range(i+1,N):
            n2 = nodes[j]
            x = tdmi_func(TS[n1], TS[n2], base=base, delay=delay)
            y = tdmi_func(TS[n2], TS[n1], base=base, delay=delay)
            TDMI[i,j] = max((x,y))
            TDMI[j,i] = TDMI[i,j]

    G_rec = nx.from_numpy_array(TDMI)
    # match node IDs between original and reconstructed network
    mapping = {i: nodes[i] for i in range(N)}
    nx.relabel_nodes(G_rec, mapping, copy=False)

    return G_rec



def jaccard_similarity(G1, G2):
    """
    Jaccard similarity between the set of edges of two networks.
    If G1 and G2 are hypergraphs, they are filtered so that 
    only the pairwise edges are considered.
    """
    list1 = list(G1.edges) if isinstance(G1, nx.Graph) else [tuple([int(i) for i in e]) for e in G1.edges.filterby("size", 2).members(dtype=list)]
    list2 = list(G2.edges) if isinstance(G2, nx.Graph) else [tuple([int(i) for i in e]) for e in G2.edges.filterby("size", 2).members(dtype=list)]
    e1 = {tuple(sorted(i)) for i in list1}
    e2 = {tuple(sorted(i)) for i in list2}
    num = len( set.intersection(e1, e2) )
    denom = len( set.union(e1, e2) )
    
    return num/denom




def expected_random_jaccard(G=None, E=None, Em=None):
    """
    Computes the expected Jaccard similarity between the network G
    and its reshuffled (or randomly reconstructed) version G', given
    that G and G' have the same number of edges.
    If G is a hypergraph, it is filtered so that 
    only the pairwise edges are considered.
    Inputs - G (nx.Graph); E (int, number of edges); Em (int, maximum number 
    of possible edges, i.e., in the complete graph).
    
    Possibility 1: Provide G and leave E=None, Em=None.
    Possibility 2: leave G=None and provide directly E and Em.
    """
    if E is None and Em is None and G is not None:
        N = len(G.nodes)
        E = len(G.edges) if isinstance(G, nx.Graph) else len(G.edges.filterby('size', 2))
        Em = N * (N - 1) // 2

    s = np.arange(max(0, 2*E - Em), E + 1)     # support of S
    p = np.exp(hypergeom.logpmf(s, Em, E, E))  # log-space to avoid overflow
    J = s / (2*E - s)                          # denominator >= E > 0 for E > 0

    return np.sum(p * J)





# ---------------------------------------------------------------------------
# Expected spectral gap and predictability gain
# ---------------------------------------------------------------------------



def spectral_gap_th(N, Q, E_p_in, mu_p_out):
    """
    Expected spectral gap of an SBM network with Q communities of equal size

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
        sg = ( ( 2*E_p_in*(1-mu_p_out) ) / ( N - Q + mu_p_out*N*(Q-1) ) )  -  2 * sqrt(2*E_p_in/N)
    else:
        n = N/Q
        d = (n-1) * E_p_in + (N-n) * mu_p_out
        sg = n * (E_p_in-mu_p_out)  -  2 * sqrt(d)
    return max(sg,0.)


def info_metrics_th_MOU(N, Q, p_in, p_out, c, a=1):
    """
    Theoretical prediction of predictability gain, causal decouplng and downward causation
    measured at the community scale, for MOU dynamics on SBM network.
    The calculation is based on the three-rates approximation.
    """
    g0 = a
    gs = a + c*N*p_out
    gf = a + c*N*(p_in + (Q-1)*p_out) / Q

    b0 = 1. / g0
    bs = (Q-1) / gs
    bf = (N-Q) / gf
    
    r_micro = ( b0 * np.exp(-g0) + bs * np.exp(-gs) + bf * np.exp(-gf) ) / (b0+bs+bf)
    r_macro = ( b0 * np.exp(-g0) + bs * np.exp(-gs) ) / (b0+bs)
    r_cross = ( b0 * np.exp(-g0) + bs * np.exp(-gs) ) / sqrt( (b0+bs) * (b0+bs+bf) )
    
    tdmi_th = np.log2( (1-r_micro**2) / (1-r_macro**2) ) / 2.
    CD_th = np.log2( (1-r_cross**2) / (1-r_macro**2) ) / 2.
    DC_th =  np.log2( (1-r_micro**2) / (1-r_cross**2) ) / 2.
    
    return tdmi_th, CD_th, DC_th

    