import numpy as np
import networkx as nx
from scipy.sparse import triu
from utils_measures import binarize_matrix



def _singular_values_from_graph(G, r=None):
    """
    Return singular values of the adjacency matrix of G,
    sorted decreasingly.
    """
    A = nx.to_numpy_array(G, weight="weight")

    # Since A is symmetric for undirected graphs:
    # singular values = abs(eigenvalues)
    evals = np.linalg.eigvalsh(A)
    svals = np.sort(np.abs(evals))[::-1]

    if r is not None:
        svals = svals[:r]

    return svals



def compute_erank(G, r=None):
    """
    Effective rank (entropy rank).

    erank = exp( -sum_i p_i log(p_i) )
    where p_i = sigma_i / sum_j sigma_j
    """

    svals = _singular_values_from_graph(G, r=r)

    total = np.sum(svals)

    # Handle empty / zero matrix
    if total == 0:
        return 0.0

    p = svals / total

    # Avoid log(0)
    p = p[p > 0]

    entropy = -np.sum(p * np.log(p))

    return float(np.exp(entropy))



def compute_srank(G, r=None):
    """
    Stable rank.

    srank = sum_i sigma_i^2 / sigma_1^2
    """

    svals = _singular_values_from_graph(G, r=r)

    if len(svals) == 0 or svals[0] == 0:
        return 0.0

    return float(np.sum(svals**2) / (svals[0]**2))



def compute_nrank(G, r=None):
    """
    n-rank.

    srank = sum_i sigma_i / sigma_1
    """

    svals = _singular_values_from_graph(G, r=r)

    if len(svals) == 0 or svals[0] == 0:
        return 0.0

    return float(np.sum(svals) / (svals[0]))



def binarize_network(G, E):
    """
    Threshold and binarize a weighted network by setting to 1 the E largest edges and to 0 the others.
    """
    Aw = nx.to_numpy_array(G)
    A_upp = np.array( triu(Aw).todense() )
    Ab = binarize_matrix(A_upp, E)
    return nx.Graph(Ab)