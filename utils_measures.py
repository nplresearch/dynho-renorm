import numpy as np
import networkx as nx
import xgi
import math
from random import shuffle
from tqdm import tqdm
from scipy.special import gammaln, logsumexp
from scipy.stats import entropy
from dynamical_renormalization import renormalize_structure, renormalize_structure_weighted, renormalize_dynamics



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



def tdmi_gauss(x, y, base=2, delay=1):
    x1 = x[:-delay]
    x2 = y[delay:]

    rho = np.corrcoef(x1, x2)[0, 1]

    # numerical safety: clip rho into valid range
    rho = np.clip(rho, -1 + 1e-12, 1 - 1e-12)

    mi = -0.5 * np.log(1 - rho**2)

    return mi / np.log(base)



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




#### CODE TO COMPUTE MEASURES OF PREDICTABILITY, RECONSTRUCTABILITY, AND EMERGENCE ACROSS RENORMALIZATION



def get_results_emergence(G, L, TS, tau_space, ag_rule='majority', tdmi=tdmi_binary):
    """
    Function to compute main quantities for predictability, reconstruction, 
    and emergence across renormalization: node tdmi, Jaccard similarity,
    causal decoupling, and downward causation.
    For a description of the parameters check docstring of renormalize_dynamics
    and tdmi_binary (or tdmi_gauss).
    """

    G_list = []
    tdmi_lists = []
    CD_lists = []
    DC_lists = []
    tdmi_lists_null = []
    CD_lists_null = []
    DC_lists_null = []
    jac = []
    jac_rand = []
    tau_list = []
    jac3 = []
    jac3_rand = []
    dOi_lists_hor = []
    dOi_lists_clq = []
    dOi_lists_ran = []
    # auxiliary dictionaries to store results from previous renorm step,
    # to avoid multiple computations of same tdmi, CD, DC, dOi.
    tdmi_prev = dict()
    CD_prev = dict()
    DC_prev = dict()
    tdmi_pairs_prev = dict()
    dOi_prev = dict()
    tdmi_prev_null = dict()
    CD_prev_null = dict()
    DC_prev_null = dict()
    nm_prev = dict()
    N_prev = 0
    
    # randomize node/time-series correspondence
    ns_rand = list(TS.keys())
    shuffle(ns_rand)
    TS_null = {n: TS[nr] for n,nr in zip(TS.keys(), ns_rand)}
    
    
    for tau in tqdm(tau_space):

        # first get node mapping from original to renormalized network
        G_new, nodes_mapping = renormalize_structure(G, L, tau)
        N_new = len(G_new.nodes)
        # check number of nodes in renormalized network for this tau and skip if already done in previous iteration
        if N_new == N_prev:
            continue

        # otherwise, compute this renormalization step
        G_list.append(G_new)
        TS_new = renormalize_dynamics(G, L, TS, tau, ag_rule, nodes_mapping)
        tau_list.append(tau)
        tdmi_dict = dict()
        CD_dict = dict()
        DC_dict = dict()
        tdmi_pairs = dict()
        dOi_dict = dict()
        # also for null model
        TS_new_null = renormalize_dynamics(G, L, TS_null, tau, ag_rule, nodes_mapping)
        tdmi_dict_null = dict()
        CD_dict_null = dict()
        DC_dict_null = dict()
        

        # predictability and emergent properties
    
        for macro_n, micro_ns in nodes_mapping.items():
            # to avoid multiple useless computation
            # copy results for same macronodes from previous tau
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
        
        if N_new>1:
                
            TDMI = np.zeros((N_new,N_new))
            nodes = sorted(TS_new.keys())
            for i in range(N_new-1):
                n1 = nodes[i]
                
                for j in range(i+1,N_new):
                    n2 = nodes[j]
                    # if already computed at previus tau-step just copy values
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
        
        if isinstance(G_new, xgi.Hypergraph) and N_new>4:
                        
            # extract h-or triangles
            triangles = [sorted(j) for j in G_new.edges.filterby("size", 3).members()]
            # extract 3-cliques
            edges = [tuple(i) for i in G_new.edges.filterby("size", 2).members()]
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
                    # if already computed at previus tau-step just copy values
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
        
            # reconstruction score of triangles across renormalization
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
        N_prev = N_new
        nm_prev = nodes_mapping.copy()
        tdmi_prev = tdmi_dict.copy()
        CD_prev = CD_dict.copy()
        DC_prev = DC_dict.copy()
        tdmi_prev_null = tdmi_dict_null.copy()
        CD_prev_null = CD_dict_null.copy()
        DC_prev_null = DC_dict_null.copy()
        tdmi_pairs_prev = tdmi_pairs.copy()
        dOi_prev = dOi_dict.copy()


        # if there is just one node left, stop renormalization
        if N_new==1:
            break

        
    results = {
        'G_list': G_list,
        'tdmi_lists': tdmi_lists,
        'CD_lists': CD_lists,
        'DC_lists': DC_lists,
        'tdmi_lists_null': tdmi_lists_null,
        'DC_lists_null': DC_lists_null,
        'CD_lists_null': CD_lists_null,
        'jac': jac,
        'jac_rand': jac_rand,
        'tau_list': tau_list
    }
    
    if isinstance(G, xgi.Hypergraph):
        results['jac3'] = jac3
        results['jac3_rand'] = jac3_rand
        results['dOi_lists_hor'] = dOi_lists_hor
        results['dOi_lists_clq'] = dOi_lists_clq
        results['dOi_lists_ran'] = dOi_lists_ran
    
    return results




def get_results_emergence_rLRG(G, L, TS, tau_space, ag_rule='majority', tdmi=tdmi_binary):
    """
    As 'get_results_emergence', but for the reconstructed Laplacian renormalization (rLRG).
    No reconstruction score is computed, and the input structure G is expected to be a nx.Graph (not hypergraph).
    """

    G_list = []
    tdmi_lists = []
    tdmi_tmn_lists = []
    tdmi_lists_null = []
    tdmi_tmn_lists_null = []
    tau_list = []
    # auxiliary dictionaries to store results from previous renorm step,
    # to avoid multiple computations of same quantities.
    tdmi_prev = dict()
    tdmi_tmn_prev = dict()
    tdmi_prev_null = dict()
    tdmi_tmn_prev_null = dict()
    nm_prev = dict()
    N_prev = 0
    
    # randomize node/time-series correspondence
    ns_rand = list(TS.keys())
    shuffle(ns_rand)
    TS_null = {n: TS[nr] for n,nr in zip(TS.keys(), ns_rand)}
    
    
    for tau in tqdm(tau_space):

        # first get node mapping from original to renormalized network
        G_new, nodes_mapping = renormalize_structure(G, L, tau)
        N_new = len(G_new.nodes)
        # check number of nodes in renormalized network for this tau and skip if already done in previous iteration
        if N_new == N_prev:
            continue

        # otherwise, compute this renormalization step
        G_list.append(G_new)
        TS_new = renormalize_dynamics(G, L, TS, tau, ag_rule, nodes_mapping)
        tau_list.append(tau)
        tdmi_dict = dict()
        tdmi_tmn_dict = dict()
        # also for null model
        TS_new_null = renormalize_dynamics(G, L, TS_null, tau, ag_rule, nodes_mapping)
        tdmi_dict_null = dict()
        tdmi_tmn_dict_null = dict()
        
        # predictability and emergent properties
    
        for macro_n, micro_ns in nodes_mapping.items():
            # to avoid multiple useless computation
            # copy results for same macronodes from previous tau
            if macro_n in nm_prev.keys() and nm_prev[macro_n]==micro_ns:
                if len(micro_ns)>1:
                    tdmi_tmn_dict[macro_n] = tdmi_tmn_prev[macro_n]
                    tdmi_tmn_dict_null[macro_n] = tdmi_tmn_prev_null[macro_n]
                else:
                    tdmi_dict[macro_n] = tdmi_prev[macro_n]
                    tdmi_dict_null[macro_n] = tdmi_prev_null[macro_n]
            else:
                TS_macro = TS_new[macro_n]
                macro_tdmi = tdmi(TS_macro, TS_macro)
                # for true macronodes
                if len(micro_ns)>1:
                    tdmi_tmn_dict[macro_n] = macro_tdmi
                else:
                    tdmi_dict[macro_n] = macro_tdmi
                # also for null model
                TS_macro = TS_new_null[macro_n]
                macro_tdmi = tdmi(TS_macro, TS_macro)
                # for true macronodes
                if len(micro_ns)>1:
                    tdmi_tmn_dict_null[macro_n] = macro_tdmi
                else:
                    tdmi_dict_null[macro_n] = macro_tdmi
                    
        # store results
        tdmi_lists.append( [i for i in tdmi_dict.values()] )
        tdmi_tmn_lists.append( [i for i in tdmi_tmn_dict.values()] )
        tdmi_lists_null.append( [i for i in tdmi_dict_null.values()] )
        tdmi_tmn_lists_null.append( [i for i in tdmi_tmn_dict_null.values()] )

        # store values of previous time step
        N_prev = N_new
        nm_prev = nodes_mapping.copy()
        tdmi_prev = tdmi_dict.copy()
        tdmi_tmn_prev = tdmi_tmn_dict.copy()
        tdmi_prev_null = tdmi_dict_null.copy()
        tdmi_tmn_prev_null = tdmi_tmn_dict_null.copy()

        # if there is just one node left, stop renormalization
        if N_new==1:
            break

    results = {
        'G_list': G_list,
        'tdmi_fake_mn_lists': tdmi_lists,
        'tdmi_true_mn_lists': tdmi_tmn_lists,
        'tdmi_fake_mn_lists_null': tdmi_lists_null,
        'tdmi_true_mn_lists_null': tdmi_tmn_lists_null,
        'tau_list': tau_list
    }
    
    return results



#### CODE FOR RECONSTRUCTION AND JACCARD SIMILARITY BETWEEN ORIGINAL AND RECONSTRUCTED NETWORK ####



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
            if delay==0:
                TDMI[i,j] = x
            else:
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
    list1 = list(G1.edges) if isinstance(G1, nx.Graph) else G1.edges.members()
    list2 = list(G2.edges) if isinstance(G2, nx.Graph) else G2.edges.members()
    e1 = {tuple(sorted(i)) for i in list1}
    e2 = {tuple(sorted(i)) for i in list2}
    num = len( set.intersection(e1, e2) )
    denom = len( set.union(e1, e2) )

    return num/denom



def log_factorial(n):
    return gammaln(n + 1) 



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
        E = len(G.edges) if isinstance(G, nx.Graph) else len(G.edges.filterby('size',2))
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




#### CODE TO COMPUTE DYNAMICAL O-INFORMATION ####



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




#### CODE TO COMPUTE EXPECTED SPECTRAL GAP ANF TDMI GAIN ####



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

    

def tdmi_gain_th_MOU(N, Q, p_in, p_out, c, a=1):

    gs = a + c*N*p_out
    gf = a + c*N*(p_in + (Q-1)*p_out) / Q
    
    r_macro = np.exp(-gs)
    r_micro = ( gf * np.exp(-gs) + (N/Q-1) * gs * np.exp(-gf) ) / (gf + (N/Q-1) * gs)

    return np.log2( (1-r_micro**2) / (1-r_macro**2) ) / 2.
