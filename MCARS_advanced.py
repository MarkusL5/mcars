"""
MCARS_advanced.py — bookkeeping for "Advanced" (per-N) target Q pairs.

For a STANDARD pair, Q(A|B) only distinguishes "neighborhoods where B is
present" from "neighborhoods where B is absent" — one number.

For an ADVANCED pair, you instead give a target Q for specific exact
counts of B (N=0, N=1, N=2, ... up to MAX_N) — so a neighborhood with
exactly 2 B's is tracked separately from one with exactly 3.

This file is deliberately separate from MCARS_base.py: it only contains
the NEW bookkeeping needed for that per-N tracking. MCARS_base.py's
fast_anneal_loop calls into this file at three points (see the
integration notes given alongside this file) — nothing in
MCARS_base.py's EXISTING standard-pair logic is changed.
"""

import numpy as np
from numba import njit

# N=0 through N=16 inclusive -> 17 bins per advanced pair. Anything above
# this has no physical meaning for this experiment (see project notes),
# so counts above MAX_N are simply not tracked at all.
MAX_N = 16
NUM_N_BINS = MAX_N + 1

# Used in the adv_targets array to mean "no target given for this N" —
# any real target Q is >= 0, so -1 is safe as a sentinel.
UNSET = -1.0


@njit(cache=True)
def init_advanced_bins(spot_counts, pairs, is_advanced, num_pairs):
    """Build the per-(pair, N) running totals from scratch, by scanning
    every neighborhood once. Called once at the start of the annealing
    loop, and again at the very end (on the final spot_counts) to get
    the authoritative "achieved Q" — never trusted mid-loop, same idea
    as calc_q_from_totals() being recomputed from scratch in
    run_mcars_math() for standard pairs.
    """
    X = spot_counts.shape[0]
    adv_sum_A = np.zeros((num_pairs, NUM_N_BINS), dtype=np.float64)
    adv_count_N = np.zeros((num_pairs, NUM_N_BINS), dtype=np.int32)
    for s in range(X):
        for i in range(num_pairs):
            if is_advanced[i]:
                cA = pairs[i, 0]
                cB = pairs[i, 1]
                n_here = spot_counts[s, cB]
                if n_here <= MAX_N:
                    adv_count_N[i, n_here] += 1
                    adv_sum_A[i, n_here] += spot_counts[s, cA]
    return adv_sum_A, adv_count_N


@njit(cache=True)
def remove_advanced_contribution(adv_sum_A, adv_count_N, spot_counts, s_idx, pairs, is_advanced, num_pairs):
    """Un-count one neighborhood's current contribution, right before its
    counts change during a swap. Mirrors what the existing standard-pair
    code does for sum_A_in_B/count_B in fast_anneal_loop's step 4 — this
    is the advanced-pair equivalent, called alongside it (not instead of
    it), since a swap can affect both standard and advanced pairs at once.
    """
    for i in range(num_pairs):
        if is_advanced[i]:
            cA = pairs[i, 0]
            cB = pairs[i, 1]
            n_here = spot_counts[s_idx, cB]
            if n_here <= MAX_N:
                adv_count_N[i, n_here] -= 1
                adv_sum_A[i, n_here] -= spot_counts[s_idx, cA]


@njit(cache=True)
def add_advanced_contribution(adv_sum_A, adv_count_N, spot_counts, s_idx, pairs, is_advanced, num_pairs):
    """Re-count one neighborhood's contribution after its counts have
    changed. The add-side counterpart to remove_advanced_contribution()
    above — called alongside the existing standard-pair code in
    fast_anneal_loop's step 6.
    """
    for i in range(num_pairs):
        if is_advanced[i]:
            cA = pairs[i, 0]
            cB = pairs[i, 1]
            n_here = spot_counts[s_idx, cB]
            if n_here <= MAX_N:
                adv_count_N[i, n_here] += 1
                adv_sum_A[i, n_here] += spot_counts[s_idx, cA]


@njit(cache=True)
def calc_advanced_loss(adv_sum_A, adv_count_N, global_sums, pairs, adv_targets, is_advanced, num_pairs, X):
    """FAST PATH — total loss contribution from all advanced pairs, as a
    single number, with no array allocation. This is what gets called on
    EVERY step of the annealing loop (millions of times), so it stays as
    cheap as possible: it does NOT compute or return individual Q_N
    values, only the number needed for the accept/reject decision.

    Per pair: average of (achieved_Q_N - target_Q_N)^2 across every N
    you actually specified a target for (unspecified N's are ignored
    entirely, per the UNSET sentinel in adv_targets).
    """
    loss = 0.0
    for i in range(num_pairs):
        if is_advanced[i]:
            cA = pairs[i, 0]
            yA = global_sums[cA] / X
            sq_err_sum = 0.0
            n_specified = 0
            for n in range(NUM_N_BINS):
                target_n = adv_targets[i, n]
                if target_n >= 0:  # i.e. not UNSET
                    if adv_count_N[i, n] == 0 or yA == 0:
                        q_n = 0.0
                    else:
                        q_n = (adv_sum_A[i, n] / adv_count_N[i, n]) / yA
                    sq_err_sum += (q_n - target_n) ** 2
                    n_specified += 1
            if n_specified > 0:
                loss += sq_err_sum / n_specified
    return loss


@njit(cache=True)
def calc_advanced_achieved(adv_sum_A, adv_count_N, global_sums, pairs, adv_targets, is_advanced, num_pairs, X):
    """SLOW(ER) PATH — same idea as calc_advanced_loss() above, but also
    returns the actual achieved Q_N value for every specified N, as a
    (num_pairs, NUM_N_BINS) grid (UNSET where no target was given for
    that N). Only call this ONCE — e.g. after the loop finishes, on
    freshly-rebuilt bins from the final spot_counts — never every step,
    since allocating this array millions of times would slow the loop
    down for no benefit (nothing mid-loop needs the individual values,
    only the total loss calc_advanced_loss() already gives you).
    """
    achieved = np.full((num_pairs, NUM_N_BINS), UNSET, dtype=np.float64)
    for i in range(num_pairs):
        if is_advanced[i]:
            cA = pairs[i, 0]
            yA = global_sums[cA] / X
            for n in range(NUM_N_BINS):
                target_n = adv_targets[i, n]
                if target_n >= 0:
                    if adv_count_N[i, n] == 0 or yA == 0:
                        q_n = 0.0
                    else:
                        q_n = (adv_sum_A[i, n] / adv_count_N[i, n]) / yA
                    achieved[i, n] = q_n
    return achieved