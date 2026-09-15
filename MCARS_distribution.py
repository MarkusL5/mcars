import numpy as np
from numba import njit

from MCARS_advanced import MAX_N, NUM_N_BINS, UNSET

CHI_SQUARED_FLOOR = 1e-9 # Error for Q=0 cases to avoid divison by 0

@njit(cache=True)
def init_distribution_bins(spot_counts, has_dist_target, num_colors): # Check for the initial distribution
    X = spot_counts.shape[0]
    dist_count_N = np.zeros((num_colors, NUM_N_BINS), dtype=np.int32)
    for s in range(X): # For all sites
        for c in range(num_colors): # And all colors
            if has_dist_target[c]: # If a site has this color
                n_here = spot_counts[s, c] # count how often
                if n_here <= MAX_N: # And if that is below inside of the distribution
                    dist_count_N[c, n_here] += 1 # save how many times x in in this site
    return dist_count_N


@njit(cache=True)
def remove_distribution_contribution(dist_count_N, spot_counts, s_idx, has_dist_target, num_colors): # Removes one spot from the distribution after a swap
    for c in range(num_colors): # For all colors
        if has_dist_target[c]: # If this color has a set distribution
            n_here = spot_counts[s_idx, c] # Check how often it is here
            if n_here <= MAX_N: # if the number of sites with that color is inside of the set distribution
                dist_count_N[c, n_here] -= 1 # Reduce it by 1


@njit(cache=True)
def add_distribution_contribution(dist_count_N, spot_counts, s_idx, has_dist_target, num_colors): #recalculates species in each affected neighborhood after a swap
    for c in range(num_colors):
        if has_dist_target[c]:
            n_here = spot_counts[s_idx, c]
            if n_here <= MAX_N:
                dist_count_N[c, n_here] += 1


@njit(cache=True)
def calc_distribution_loss(dist_count_N, dist_targets, has_dist_target, num_colors, X):
    loss = 0.0
    for c in range(num_colors):
        if has_dist_target[c]:
            sq_err_sum = 0.0
            n_specified = 0
            for n in range(NUM_N_BINS):
                target_p = dist_targets[c, n]
                if target_p >= 0:  # If this pair has a target Q value
                    achieved_p = dist_count_N[c, n] / X
                    sq_err_sum += (achieved_p - target_p) ** 2 / (target_p + CHI_SQUARED_FLOOR) #Chi squared error for prob distributions
                    n_specified += 1
            if n_specified > 0:
                loss += sq_err_sum / n_specified
    return loss


@njit(cache=True)
def calc_distribution_achieved(dist_count_N, num_colors, X): # Much slower version of calc_distribution_loss, only ran once at the end to get exact values
    achieved = np.zeros((num_colors, NUM_N_BINS), dtype=np.float64)
    for c in range(num_colors):
        for n in range(NUM_N_BINS):
            achieved[c, n] = dist_count_N[c, n] / X
    return achieved