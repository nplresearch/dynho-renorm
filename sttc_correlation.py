"""
Spike Time Tiling Coefficient (STTC)
=====================================

Implementation of the STTC measure of spike train correlation, as defined in:

    Cutts, C. S., & Eglen, S. J. (2014). Detecting Pairwise Correlations in
    Spike Trains: An Objective Comparison of Methods and Application to the
    Study of Retinal Waves. Journal of Neuroscience, 34(43), 14288-14303.

For two spike trains A and B recorded over a total duration T:

    STTC = 1/2 * [ (PA - TB) / (1 - PA*TB) + (PB - TA) / (1 - PB*TA) ]

where:
    TA = proportion of the total recording time that lies within +/- dt of
         any spike in train A (i.e. the fraction of time "tiled" by A).
    TB = same quantity for train B.
    PA = proportion of spikes in A that lie within +/- dt of at least one
         spike in B.
    PB = proportion of spikes in B that lie within +/- dt of at least one
         spike in A.

Important detail from the paper: when computing TA/TB, the +/-dt windows
("tiles") placed around each spike can overlap if spikes occur close
together. These overlapping regions must be counted only once, not once
per spike. This implementation handles that correctly by merging
overlapping intervals before summing their total covered duration.
"""

from functools import partial

import numpy as np
from multiprocess import Pool


def _tiled_time_fraction(spike_times, dt, T):
    """
    Compute TA (or TB): the fraction of the total time T that lies within
    +/- dt of at least one spike in `spike_times`.

    Overlapping tiles (intervals [t - dt, t + dt]) are merged so they are
    only counted once, as required by the STTC definition.

    Parameters
    ----------
    spike_times : 1D array of spike time indices (sorted or unsorted).
    dt : float
        Half-width of the tiling window (same units as spike_times).
    T : float
        Total duration of the recording (same units as spike_times).

    Returns
    -------
    float
        Fraction of total time covered by the (merged) tiles, in [0, 1].
    """
    if len(spike_times) == 0:
        return 0.0

    spike_times = np.sort(spike_times)
    starts = np.clip(spike_times - dt, 0, T)
    ends = np.clip(spike_times + dt, 0, T)

    covered = 0.0
    cur_start, cur_end = starts[0], ends[0]
    for s, e in zip(starts[1:], ends[1:]):
        if s <= cur_end:
            # overlapping (or touching) tile: extend current merged interval
            if e > cur_end:
                cur_end = e
        else:
            # disjoint: close off previous interval, start a new one
            covered += cur_end - cur_start
            cur_start, cur_end = s, e
    covered += cur_end - cur_start

    return covered / T


def _prop_spikes_near(spikes_A, spikes_B_sorted, dt):
    """
    Compute PA (or PB): the proportion of spikes in `spikes_A` that fall
    within +/- dt of at least one spike in `spikes_B_sorted`.

    Uses binary search (np.searchsorted) for O(n log n) efficiency instead
    of an O(n*m) all-pairs comparison.

    Parameters
    ----------
    spikes_A : 1D array of spike times for train A.
    spikes_B_sorted : 1D array of spike times for train B, must be sorted.
    dt : float
        Tolerance window.

    Returns
    -------
    float
        Proportion of spikes_A within dt of some spike in spikes_B_sorted.
    """
    if len(spikes_A) == 0 or len(spikes_B_sorted) == 0:
        return 0.0

    idx = np.searchsorted(spikes_B_sorted, spikes_A)
    n_B = len(spikes_B_sorted)

    left_idx = np.clip(idx - 1, 0, n_B - 1)
    right_idx = np.clip(idx, 0, n_B - 1)

    close = (np.abs(spikes_B_sorted[left_idx] - spikes_A) <= dt) | \
            (np.abs(spikes_B_sorted[right_idx] - spikes_A) <= dt)

    return np.count_nonzero(close) / len(spikes_A)


def sttc_pair(spikes_A, spikes_B, dt, T):
    """
    Compute the STTC between two individual spike trains.

    Parameters
    ----------
    spikes_A, spikes_B : 1D arrays of spike time indices.
    dt : float
        Synchronicity window (+/- dt), in the same units as spike times.
    T : float
        Total recording duration, in the same units as spike times.

    Returns
    -------
    float
        STTC value in [-1, 1]. Returns np.nan if either train has no spikes
        (STTC is undefined in that case, following the convention used in
        most STTC implementations, e.g. the original Cutts & Eglen code).
    """
    if len(spikes_A) == 0 or len(spikes_B) == 0:
        return np.nan

    spikes_B_sorted = np.sort(spikes_B)
    spikes_A_sorted = np.sort(spikes_A)

    TA = _tiled_time_fraction(spikes_A_sorted, dt, T)
    TB = _tiled_time_fraction(spikes_B_sorted, dt, T)
    PA = _prop_spikes_near(spikes_A_sorted, spikes_B_sorted, dt)
    PB = _prop_spikes_near(spikes_B_sorted, spikes_A_sorted, dt)

    term1 = 0.0 if PA * TB == 1 else (PA - TB) / (1 - PA * TB)
    term2 = 0.0 if PB * TA == 1 else (PB - TA) / (1 - PB * TA)

    return 0.5 * (term1 + term2)


def sttc_matrix(data, dt=1):
    """
    Compute the pairwise STTC matrix for a set of binary spike trains.

    Parameters
    ----------
    data : ndarray, shape (N, T)
        Binary spike matrix. N = number of neurons, T = number of time
        points (bins). Entry data[i, t] == 1 means neuron i spiked at
        time bin t; 0 means no spike.
    dt : float, optional (default=3)
        Synchronicity window (+/- dt), in units of time bins. This is the
        "Delta t" parameter from the paper and should be chosen based on
        the timescale of correlations you're interested in.

    Returns
    -------
    ndarray, shape (N, N)
        Symmetric matrix of STTC values. Diagonal entries are 1.0.
        Entries involving a silent neuron (no spikes at all) are np.nan.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError("data must be a 2D array of shape (N, T)")

    N, T = data.shape

    # Extract spike time indices for each neuron once, up front.
    spike_lists = [np.flatnonzero(data[i]).astype(float) for i in range(N)]

    M = np.full((N, N), np.nan, dtype=float)

    for i in range(N):
        if len(spike_lists[i]) > 0:
            M[i, i] = 1.0
        for j in range(i + 1, N):
            val = sttc_pair(spike_lists[i], spike_lists[j], dt, T)
            M[i, j] = val
            M[j, i] = val

    return M





# ---------------------------------------------------------------------------
# CORRELATION THRESHOLDING
# ---------------------------------------------------------------------------



def keep_top_percent(matrix: np.ndarray, pct: float) -> np.ndarray:
    """
    Keep only the top `pct` fraction of values
    in an NxN matrix, zeroing out the rest.

    Parameters
    ----------
    matrix : np.ndarray
        NxN (possibly asymmetric) matrix.
    pct : float
        Fraction of entries to keep, e.g. 0.05 keeps top 5%.

    Returns
    -------
    np.ndarray
        Matrix of the same shape, with only the top `pct` largest values
        retained and everything else set to 0.
    """
    if not (0 < pct <= 1):
        raise ValueError("pct must be in (0, 1]")

    mat = np.asarray(matrix, dtype=float)
    flat = mat.flatten()
    n = flat.size
    k = max(1, int(np.ceil(n * pct)))

    # Find the threshold value for the top k entries
    # argpartition is O(n), avoids full sort
    threshold_idx = np.argpartition(flat, -k)[-k:]
    threshold = flat[threshold_idx].min()

    result = np.where(mat >= threshold, mat, 0.0)
    return result
