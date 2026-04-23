import numpy as np
#from tqdm import tqdm
from scipy.linalg import expm
from scipy.sparse._csr import csr_array
from scipy.sparse.csgraph import connected_components
from functools import lru_cache

def binary_search_tau(computer, target_size, tau_min, tau_max, max_iter, tolerance=1e-10):
    lo, hi = tau_min, tau_max
    best_tau = np.nan
    
    for iteration in range(max_iter):
        # Check convergence
        if hi - lo < tolerance:
            break
            
        mid = (lo + hi) / 2
        k_mid = computer.num_components_from_tau(mid)
        
        if k_mid == target_size:
            best_tau = mid
            hi = mid
        elif k_mid > target_size:
            lo = mid  
        else:
            hi = mid
    
    return best_tau


def zeta_optimized(rho):
    """
    Most concise vectorized implementation
    Equivalent to zeta[i, j] = 1 if rho[i,j] >= min([rho[i,i], rho[j,j]]) else 0
    """
    diag = np.diag(rho)
    return (rho >= np.minimum.outer(diag, diag)).astype(int)

class TauComputer:
    """Class to encapsulate tau computation with caching and optimizations"""
    
    def __init__(self, L, cache_size=1000):
        self.L = L
        self.nL = L.todense() if isinstance(L, csr_array) else L
        self.n = L.shape[0]
        
        # Create a cached version of the expensive computation
        @lru_cache(maxsize=cache_size)
        def _cached_num_components(tau_key):
            # Convert back from hashable key
            tau = np.frombuffer(tau_key, dtype=np.float64)[0]
            return self._compute_components(tau)
        
        self._cached_num_components = _cached_num_components
    
    def _compute_components(self, tau):
        """Core computation without caching"""
        rho = expm(-tau * self.nL)
        norm_rho = rho / np.trace(rho)
        z = zeta_optimized(norm_rho)
        n_comp, _ = connected_components(z, directed=False)
        return n_comp
    
    def num_components_from_tau(self, tau):
        """Get number of components with caching"""
        # Create hashable key for caching
        tau_key = np.array([tau], dtype=np.float64).tobytes()
        return self._cached_num_components(tau_key)


def compute_min_taus_for_selected_sizes(L, target_sizes, tau_min=1e-8, tau_max=1e8, min_iter=30, max_iter=800, tau_tolerance=1e-50):
    """
    Compute tau only for selected sizes.

    Parameters
    ----------
    L : np.ndarray
        Input Laplacian matrix
    target_sizes : list or iterable
        Sizes for which tau should be computed
    """

    n = L.shape[0]

    # Initialize result dict ONLY for requested sizes
    size_to_tau = {s: np.nan for s in target_sizes}

    computer = TauComputer(L)

    # Boundary values
    k_max = computer.num_components_from_tau(tau_min)
    k_min = computer.num_components_from_tau(tau_max)

    #print('k_min:', k_min, ' k_max:', k_max)

    #Select only sizes attainable within the tau_range inputted
    min_target_size, max_target_size = min(target_sizes), max(target_sizes)
    # Identify reachable sizes
    reachable_sizes = [s for s in target_sizes if k_min <= s <= k_max]
    unreachable_sizes = [s for s in target_sizes if s < k_min or s > k_max]
    if unreachable_sizes:
        print(f"Warning: These sizes are not in achievable range {(k_min, k_max)}: {unreachable_sizes}")

    iter_bound = min_iter
    remaining_sizes = list(size_to_tau.keys())

    while remaining_sizes and iter_bound <= max_iter:
        for size in remaining_sizes:#, desc="Processing selected sizes"):
            found_tau = binary_search_tau(
                computer,
                size,
                tau_min,
                tau_max,
                iter_bound,
                tau_tolerance
            )
            size_to_tau[size] = found_tau

        iter_bound += 10
        remaining_sizes = [
            s for s in remaining_sizes if np.isnan(size_to_tau[s])
        ]

    # Optional: handle size n if requested
    if n in size_to_tau and (n - 1) in size_to_tau:
        if not np.isnan(size_to_tau.get(n - 1, np.nan)):
            eps = (tau_max - tau_min) / (2 ** min_iter)
            size_to_tau[n] = max(size_to_tau[n - 1] - eps, tau_min)

    return size_to_tau
