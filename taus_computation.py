import numpy as np
from tqdm import tqdm
from scipy.linalg import expm
from scipy.sparse._csr import csr_array
from scipy.sparse.csgraph import connected_components
from functools import lru_cache
import time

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

def compute_min_taus_for_each_size_optimized(L, tau_min=1e-5, tau_max=1e5, 
                                           min_iter=30, max_iter=500, 
                                           tau_tolerance=1e-10):
    """
    Optimized version with several improvements:
    1. Caching of expensive computations
    2. Better convergence criteria
    3. Adaptive search strategy
    4. Early termination
    """
    n = L.shape[0]
    size_to_tau = {i: np.nan for i in range(1, n)}
    
    # Initialize the computer with caching
    computer = TauComputer(L)
    
    # Pre-compute boundary values to guide search
    k_min = computer.num_components_from_tau(tau_min)
    k_max = computer.num_components_from_tau(tau_max)
    
    #print(f"Components at tau_min ({tau_min}): {k_min}")
    #print(f"Components at tau_max ({tau_max}): {k_max}")
    
    # Only search for sizes that are actually achievable
    searchable_sizes = [s for s in range(k_max, k_min + 1) if s < n]
    
    iter_bound = min_iter
    remaining_sizes = [s for s in searchable_sizes if np.isnan(size_to_tau[s])]
    
    while remaining_sizes and iter_bound <= max_iter:
        #print(f'Current iter bound: {iter_bound}')
        
        for size in tqdm(remaining_sizes, desc="Processing sizes"):
            found_tau = binary_search_tau(computer, size, tau_min, tau_max, 
                                        iter_bound, tau_tolerance)
            size_to_tau[size] = found_tau
            
            #if not np.isnan(found_tau):
            #    print(f'Size: {size} | tau: {found_tau:.6e}')
        
        iter_bound += 10
        remaining_sizes = [s for s in searchable_sizes if np.isnan(size_to_tau[s])]
    
    # Handle the final size
    if n-1 in size_to_tau and not np.isnan(size_to_tau[n-1]):
        eps = (tau_max - tau_min) / (2**min_iter)
        size_to_tau[n] = max(size_to_tau[n-1] - eps, tau_min)
    
    return size_to_tau

def get_proper_tau_space(L, nr_points, tau_min=1e-5, tau_max=1e5, 
                  max_iter=100, 
                  tau_tolerance=1e-6):
    
    n = L.shape[0]
    
    # Initialize the computer with caching
    computer = TauComputer(L)
    
    # Pre-compute boundary values to guide search
    #size_min = computer.num_components_from_tau(tau_min)
    #size_max = computer.num_components_from_tau(tau_max)
    #print(f"Components at tau_min ({tau_min}): {size_min}")
    #print(f"Components at tau_max ({tau_max}): {size_max}")

    lower_bound_tau = binary_search_tau(computer, n-1, tau_min, tau_max, 
                                        max_iter, tau_tolerance)
    #To ensure we get the largest tau that produces n connected components
    #we need to pick a slightly smaller tau
    lower_bound_tau = lower_bound_tau - tau_tolerance
    
    upper_bound_tau = binary_search_tau(computer, 1, tau_min, tau_max, 
                                        max_iter, tau_tolerance)
    
    ## CHECKS
    #print(f"Lower bound tau for size {n}: {lower_bound_tau}")
    #print(f"Upper bound tau for size 1: {upper_bound_tau}")

    #size_lower_bound_tau = computer.num_components_from_tau(lower_bound_tau)
    #size_upper_bound_tau = computer.num_components_from_tau(upper_bound_tau)

    #print(f"Size for Lower bound tau: {size_lower_bound_tau}")
    #print(f"Size for Upper bound tau: {size_upper_bound_tau}")

    #size_lower_bound_tau_plus_eps = computer.num_components_from_tau(lower_bound_tau+tau_tolerance)
    #size_upper_bound_tau_minus_eps = computer.num_components_from_tau(upper_bound_tau-tau_tolerance)

    #print(f"Size for Lower bound tau+eps: {size_lower_bound_tau_plus_eps}")
    #print(f"Size for Upper bound tau-eps: {size_upper_bound_tau_minus_eps}")

    return np.logspace(np.log10(lower_bound_tau), np.log10(upper_bound_tau), nr_points)