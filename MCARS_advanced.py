import numpy as np
from numba import njit

MAX_N = 16
NUM_N_BINS = MAX_N + 1

UNSET = -1.0

@njit(cache=True)
def init_advanced_bins(spot_counts, pairs, is_advanced, num_pairs):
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