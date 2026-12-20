import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import math
import random
from numba import njit
import matplotlib
matplotlib.use('Agg')  # Forces the fast, C++ rendering backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable

from MCARS_advanced import (init_advanced_bins, remove_advanced_contribution, add_advanced_contribution, calc_advanced_loss, calc_advanced_achieved, NUM_N_BINS, UNSET)
from MCARS_distribution import (init_distribution_bins, remove_distribution_contribution, add_distribution_contribution, calc_distribution_loss, calc_distribution_achieved,)

# Neighbor shells on the hex lattice sit at exact distances (1, sqrt(3), 2, ...). Floating-point rounding puts some of
# them a hair outside an integer radius, so a small tolerance is added to make r=1 and r=2 include the full shell.
NEIGHBOR_TOL = 1e-6

@njit(cache=True)
def calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, is_advanced, X):
    loss = 0.0  # Total loss 0 at the beginning
    num_pairs = len(pairs)  # Holds Q pairs as defined by the user
    q_vals = np.zeros(num_pairs, dtype=np.float64)  # Fills the q values with 0 at the start

    for i in range(num_pairs):  # Iterates through all pairs
        cA = pairs[i, 0]  # cA is the first one in that list
        cB = pairs[i, 1]  # cB is the second one
        target = targets[i]  # Defines the target Q value of pair i
        yA = global_sums[cA] / X  # Defines the global yield of cA

        if count_B[i] == 0 or yA == 0:  # safety check to avoid division by 0
            q_val = 0.0  # make Q=0 if there is no B or A
        else:
            local_mean = sum_A_in_B[i] / count_B[i]  # Otherwise calculate the conditional yield
            q_val = local_mean / yA  # And calculate Q

        q_vals[i] = q_val  # Applies the calculated Q to the complete list of Qs
        if not is_advanced[i]:
            loss += (q_val - target) ** 2

    return loss, q_vals

@njit(cache=True) #Performs a few swaps and measures the extend of delta loss to calculate the annealing steps from that
def sample_delta_loss(colors_int, spot_counts, p2s, pairs, targets, num_colors, is_advanced, adv_targets, has_dist_target, dist_targets, num_samples, seed_value):
    random.seed(seed_value) # Takes the random seed
    total_points = len(colors_int)
    X = spot_counts.shape[0] # X is the length of the matrix and thus the total number of lattice sites
    num_pairs = len(pairs)

    global_sums = np.zeros(num_colors, dtype=np.float64)
    sum_A_in_B = np.zeros(num_pairs, dtype=np.float64)
    count_B = np.zeros(num_pairs, dtype=np.int32)

    for s in range(X): # calculate loss after a random swap like a normal step would do as well
        for c in range(num_colors):
            global_sums[c] += spot_counts[s, c]
        for i in range(num_pairs):
            cA = pairs[i, 0]
            cB = pairs[i, 1]
            if spot_counts[s, cB] > 0:
                count_B[i] += 1
                sum_A_in_B[i] += spot_counts[s, cA]

    curr_loss, _ = calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, is_advanced, X)
    adv_sum_A, adv_count_N = init_advanced_bins(spot_counts, pairs, is_advanced, num_pairs)
    curr_loss += calc_advanced_loss(adv_sum_A, adv_count_N, global_sums, pairs, adv_targets, is_advanced, num_pairs, X)
    dist_count_N = init_distribution_bins(spot_counts, has_dist_target, num_colors)
    curr_loss += calc_distribution_loss(dist_count_N, dist_targets, has_dist_target, num_colors, X)

    deltas = np.zeros(num_samples, dtype=np.float64)
    affected_spots = np.empty(p2s.shape[1] * 2, dtype=np.int32)
    collected = 0

    while collected < num_samples: # num_samples is 2000 by default, and thus 2000 test swaps are done
        p1 = random.randint(0, total_points - 1)
        p2 = random.randint(0, total_points - 1)
        c1 = colors_int[p1]
        c2 = colors_int[p2]
        if c1 == c2:
            continue  # skips steps where species are identical and doesn't count it either. 2000 steps means 2000 real steps

        idx = 0
        for i in range(p2s.shape[1]):
            s_idx1 = p2s[p1, i]
            if s_idx1 != -1:
                affected_spots[idx] = s_idx1
                idx += 1
            s_idx2 = p2s[p2, i]
            if s_idx2 != -1:
                affected_spots[idx] = s_idx2
                idx += 1
        num_affected = idx

        for i in range(num_affected):
            s_idx = affected_spots[i]
            is_duplicate = False
            for k in range(i):
                if affected_spots[k] == s_idx:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue
            remove_advanced_contribution(adv_sum_A, adv_count_N, spot_counts, s_idx, pairs, is_advanced, num_pairs)
            remove_distribution_contribution(dist_count_N, spot_counts, s_idx, has_dist_target, num_colors)
            for c in range(num_colors):
                global_sums[c] -= spot_counts[s_idx, c]
            for j in range(num_pairs):
                cA = pairs[j, 0]
                cB = pairs[j, 1]
                if spot_counts[s_idx, cB] > 0:
                    count_B[j] -= 1
                    sum_A_in_B[j] -= spot_counts[s_idx, cA]

        for i in range(p2s.shape[1]):
            s_idx = p2s[p1, i]
            if s_idx != -1:
                spot_counts[s_idx, c1] -= 1
                spot_counts[s_idx, c2] += 1
            s_idx = p2s[p2, i]
            if s_idx != -1:
                spot_counts[s_idx, c2] -= 1
                spot_counts[s_idx, c1] += 1

        for i in range(num_affected):
            s_idx = affected_spots[i]
            is_duplicate = False
            for k in range(i):
                if affected_spots[k] == s_idx:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue
            for c in range(num_colors):
                global_sums[c] += spot_counts[s_idx, c]
            for j in range(num_pairs):
                cA = pairs[j, 0]
                cB = pairs[j, 1]
                if spot_counts[s_idx, cB] > 0:
                    count_B[j] += 1
                    sum_A_in_B[j] += spot_counts[s_idx, cA]
            add_advanced_contribution(adv_sum_A, adv_count_N, spot_counts, s_idx, pairs, is_advanced, num_pairs)
            add_distribution_contribution(dist_count_N, spot_counts, s_idx, has_dist_target, num_colors)

        new_loss, _ = calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, is_advanced, X)
        new_loss += calc_advanced_loss(adv_sum_A, adv_count_N, global_sums, pairs, adv_targets, is_advanced, num_pairs, X)
        new_loss += calc_distribution_loss(dist_count_N, dist_targets, has_dist_target, num_colors, X)

        deltas[collected] = new_loss - curr_loss
        collected += 1

        for i in range(p2s.shape[1]):
            s_idx = p2s[p1, i]
            if s_idx != -1:
                spot_counts[s_idx, c1] += 1
                spot_counts[s_idx, c2] -= 1
            s_idx = p2s[p2, i]
            if s_idx != -1:
                spot_counts[s_idx, c2] += 1
                spot_counts[s_idx, c1] -= 1
        global_sums[:] -= (spot_counts[0, 0] * 0)  # no-op line removed below — see note
        adv_sum_A, adv_count_N = init_advanced_bins(spot_counts, pairs, is_advanced, num_pairs)
        dist_count_N = init_distribution_bins(spot_counts, has_dist_target, num_colors)
        global_sums = np.zeros(num_colors, dtype=np.float64)
        sum_A_in_B = np.zeros(num_pairs, dtype=np.float64)
        count_B = np.zeros(num_pairs, dtype=np.int32)
        for s in range(X):
            for c in range(num_colors):
                global_sums[c] += spot_counts[s, c]
            for i in range(num_pairs):
                cA = pairs[i, 0]
                cB = pairs[i, 1]
                if spot_counts[s, cB] > 0:
                    count_B[i] += 1
                    sum_A_in_B[i] += spot_counts[s, cA]

    return deltas

@njit(cache=True)
def fast_anneal_loop(colors_int, spot_counts, p2s, pairs, targets, iterations, temp, cooling, num_colors, is_advanced, adv_targets, has_dist_target, dist_targets, seed_value):
    random.seed(seed_value) # ensures a random outcome of the simulation
    # Total counts
    count_acc_good = 0
    count_acc_bad = 0
    count_rejected = 0
    count_skipped = 0

    # Counts for the last 10,000 steps
    last_acc_good = 0
    last_acc_bad = 0
    last_rejected = 0
    last_skipped = 0

    total_points = len(colors_int)  # Amount of defined species
    X = spot_counts.shape[0]  # X is now every single spot
    num_pairs = len(pairs)  # Amount of defined Qs

    # 1. Initial sampling at step 0
    global_sums = np.zeros(num_colors, dtype=np.float64)  # creates arrays of all ion yields
    sum_A_in_B = np.zeros(num_pairs, dtype=np.float64)  # The same for conditional yields
    count_B = np.zeros(num_pairs, dtype=np.int32)  # How many samples (spectra) contain B

    for s in range(X):  # Probes the entire grid, spot by spot
        for c in range(num_colors):  # And adds all detected species (colors) to the list
            global_sums[c] += spot_counts[s, c]
        for i in range(num_pairs):  # Now checks if any sample has ion B (for each Q pair) in it and then increases the B count by 1
            cA = pairs[i, 0]
            cB = pairs[i, 1]
            if spot_counts[s, cB] > 0:  # If a spot has B
                count_B[i] += 1  # Increase counter of B
                sum_A_in_B[i] += spot_counts[s, cA]  # Also increase A in B when B is detected

    curr_loss, curr_qs = calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, is_advanced, X)  # Calculate Q from these lists (with the function above)
    adv_sum_A, adv_count_N = init_advanced_bins(spot_counts, pairs, is_advanced, num_pairs) # Advanced pairs get their own bins, tracked alongside of standard bins.
    curr_loss += calc_advanced_loss(adv_sum_A, adv_count_N, global_sums, pairs, adv_targets, is_advanced, num_pairs, X)
    dist_count_N = init_distribution_bins(spot_counts, has_dist_target, num_colors) #Used when advanced probability distributions are used for a spcies
    curr_loss += calc_distribution_loss(dist_count_N, dist_targets, has_dist_target, num_colors, X)
    
    # 2. Setup History
    log_interval = max(10000, iterations // 2000)
    log_size = iterations // log_interval
    history_steps = np.zeros(log_size, dtype=np.int64)  # Create lists for all the logs and fill them with 0
    history_losses = np.zeros(log_size, dtype=np.float64)
    history_temps = np.zeros(log_size, dtype=np.float64)
    history_swaps = np.zeros((log_size, 4), dtype=np.int64)
    history_qs = np.zeros((log_size, num_pairs), dtype=np.float64)
    history_adv_qs = np.zeros((log_size, num_pairs, NUM_N_BINS), dtype=np.float64)
    log_idx = 0

    affected_spots = np.empty(p2s.shape[1] * 2, dtype=np.int32)  # Defines an empty array for the spots that will swap at each step

    for step in range(iterations):
        if step % log_interval == 0 and log_idx < log_size:  # Enters the loop if step % log interval is 0. And then logs all the data
            history_steps[log_idx] = step
            history_losses[log_idx] = curr_loss
            history_temps[log_idx] = temp
            for q_i in range(num_pairs):
                history_qs[log_idx, q_i] = curr_qs[q_i]
            history_adv_qs[log_idx] = calc_advanced_achieved(adv_sum_A, adv_count_N, global_sums, pairs, adv_targets, is_advanced, num_pairs, X)
            history_swaps[log_idx, 0] = count_acc_good - last_acc_good # Calculate good, bad, rejected and skipped steps for the past X steps
            history_swaps[log_idx, 1] = count_acc_bad - last_acc_bad
            history_swaps[log_idx, 2] = count_rejected - last_rejected
            history_swaps[log_idx, 3] = count_skipped - last_skipped
            # Update the lists
            last_acc_good = count_acc_good
            last_acc_bad = count_acc_bad
            last_rejected = count_rejected
            last_skipped = count_skipped

            log_idx += 1

        p1 = random.randint(0, total_points - 1)  # Choose a random spot to swap
        p2 = random.randint(0, total_points - 1)  # With another random spot
        c1 = colors_int[p1]  # Check the color(species) of p1
        c2 = colors_int[p2]  # and p2

        if c1 == c2:
            count_skipped += 1
            temp *= cooling
            continue

        # Snapshot the memory so I can go back to a previous state in case a swap is rejected
        old_global_sums = global_sums.copy()
        old_sum_A_in_B = sum_A_in_B.copy()
        old_count_B = count_B.copy()
        old_adv_sum_A = adv_sum_A.copy()
        old_adv_count_N = adv_count_N.copy()
        old_dist_count_N = dist_count_N.copy()

        # 3. Gather all spots touched by p1 or p2
        idx = 0
        for i in range(p2s.shape[1]):  # Check the columns of matrix p2s
            s_idx1 = p2s[p1, i]  # p1 is the randomly swapped spot from earlier (gets the row), i is the column we iterate over
            if s_idx1 != -1:  # it says -1 in p2s if a certain probe radius does not contain an ion. So this checks if a certain probe detected ion p1
                affected_spots[idx] = s_idx1  # add the index of that ion to the list of affected probes by the swap
                idx += 1
            s_idx2 = p2s[p2, i]
            if s_idx2 != -1:  # the same for p2, the second swapped ion
                affected_spots[idx] = s_idx2
                idx += 1
        num_affected = idx  # total number of affected probes

        # 4. Remove the old states of the affected probes
        for i in range(num_affected):  # for all affected probes...
            s_idx = affected_spots[i]
            is_duplicate = False  # ...unless they are a duplicate and have already been processed...
            for k in range(i):  # ...(which we check here)...
                if affected_spots[k] == s_idx:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue
            remove_advanced_contribution(adv_sum_A, adv_count_N, spot_counts, s_idx, pairs, is_advanced, num_pairs)
            remove_distribution_contribution(dist_count_N, spot_counts, s_idx, has_dist_target, num_colors)

            for c in range(num_colors):
                global_sums[c] -= spot_counts[s_idx, c]  # ... remove them from the list of counts
            for j in range(num_pairs):  # Then go through all Q pairs
                cA = pairs[j, 0]
                cB = pairs[j, 1]
                if spot_counts[s_idx, cB] > 0:  # If there is a B in that probe
                    count_B[j] -= 1  # deduce that B probe from the total
                    sum_A_in_B[j] -= spot_counts[s_idx, cA]  # And also all As from the conditional yields

        # 5. Apply the physical swap
        for i in range(p2s.shape[1]):  # Go through all columns of p2s
            s_idx = p2s[p1, i]  # find the ID of all spots
            if s_idx != -1:  # if it is a probe that covers the swapped spot
                spot_counts[s_idx, c1] -= 1  # reduce one c1 color from there
                spot_counts[s_idx, c2] += 1  # and add one c2 color
            s_idx = p2s[p2, i]  # then the same for p2
            if s_idx != -1:
                spot_counts[s_idx, c2] -= 1
                spot_counts[s_idx, c1] += 1

        # 6. Add the new states of the affected spots. Almost identical to 4, but inverse
        for i in range(num_affected):
            s_idx = affected_spots[i]
            is_duplicate = False
            for k in range(i):
                if affected_spots[k] == s_idx:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue

            for c in range(num_colors):
                global_sums[c] += spot_counts[s_idx, c]
            for j in range(num_pairs):
                cA = pairs[j, 0]
                cB = pairs[j, 1]
                if spot_counts[s_idx, cB] > 0:
                    count_B[j] += 1
                    sum_A_in_B[j] += spot_counts[s_idx, cA]
            add_advanced_contribution(adv_sum_A, adv_count_N, spot_counts, s_idx, pairs, is_advanced, num_pairs) # contribution of advanced Q pairs
            add_distribution_contribution(dist_count_N, spot_counts, s_idx, has_dist_target, num_colors) # Contribution of P(N) dist

        new_loss, new_qs = calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, is_advanced, X)  # Calculate new loss
        new_loss += calc_advanced_loss(adv_sum_A, adv_count_N, global_sums, pairs, adv_targets, is_advanced, num_pairs, X) # Also include advanced loss
        new_loss += calc_distribution_loss(dist_count_N, dist_targets, has_dist_target, num_colors, X) # Add loss for P(N) dist

        # Metropolis-Hastings accept or reject
        if new_loss < curr_loss: # Accepted: Good Swap (Decreased Loss)
            colors_int[p1] = c2
            colors_int[p2] = c1
            curr_loss = new_loss
            curr_qs = new_qs
            count_acc_good += 1
        elif new_loss > curr_loss and math.exp(-(new_loss - curr_loss) / temp) > random.random(): # Accepted: Bad Swap (Thermal Jump)
            colors_int[p1] = c2
            colors_int[p2] = c1
            curr_loss = new_loss
            curr_qs = new_qs
            count_acc_bad += 1
        else: # Rejected: Failed Metropolis
            count_rejected += 1
            for i in range(p2s.shape[1]):  # same loop as in 5 but inverse
                s_idx = p2s[p1, i]
                if s_idx != -1:
                    spot_counts[s_idx, c1] += 1
                    spot_counts[s_idx, c2] -= 1
                s_idx = p2s[p2, i]
                if s_idx != -1:
                    spot_counts[s_idx, c2] += 1
                    spot_counts[s_idx, c1] -= 1

            # Rollback the previous state
            global_sums[:] = old_global_sums
            sum_A_in_B[:] = old_sum_A_in_B
            count_B[:] = old_count_B
            adv_sum_A[:] = old_adv_sum_A
            adv_count_N[:] = old_adv_count_N
            dist_count_N[:] = old_dist_count_N

        temp *= cooling  # apply cooling

    swap_counts = np.array([count_acc_good, count_acc_bad, count_rejected, count_skipped], dtype=np.int64)

    return colors_int, spot_counts, history_steps[:log_idx], history_losses[:log_idx], history_temps[:log_idx], history_qs[:log_idx], history_swaps[:log_idx], swap_counts, history_adv_qs[:log_idx]

def build_simulation_setup(n, name_list, ratios, radius, target_Qs, advanced_target_Qs, distribution_targets, seed=None):
    if n % 2 != 0:
        # Every other row is shifted by half a site, so the periodic boundary only lines up when the number of rows is even
        raise ValueError(f"Grid size must be an even number (got {n}); odd sizes break the periodic boundary of the hex lattice.")
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    xx, yy = x.astype(float), y.astype(float)
    xx[::2] += 0.5
    yy *= np.sqrt(3) / 2
    coords = np.column_stack((xx.flatten(), yy.flatten()))
    total_points = len(coords)

    n2i = {name: i for i, name in enumerate(name_list)}

    final_ratios = np.array(ratios) / sum(ratios)
    counts = np.floor(final_ratios * total_points).astype(int)
    while counts.sum() < total_points:
        counts[np.argmax(final_ratios)] += 1

    colors_int = np.zeros(total_points, dtype=int)
    cursor = 0
    for i, count in enumerate(counts):
        colors_int[cursor:cursor + count] = i
        cursor += count
    np.random.default_rng(seed).shuffle(colors_int)  # Seeded so the starting surface is reproducible too

    box_width = float(n)
    box_height = float(n * (np.sqrt(3) / 2))
    tree = cKDTree(coords, boxsize=[box_width, box_height])
    X_actual = total_points
    spots = tree.query_ball_point(coords, r=radius + NEIGHBOR_TOL)

    spot_counts = np.zeros((X_actual, len(name_list)), dtype=np.int32)
    point_to_spots_list = [[] for _ in range(total_points)]
    for s_idx, p_indices in enumerate(spots):
        for p_idx in p_indices:
            point_to_spots_list[p_idx].append(s_idx)
            spot_counts[s_idx, colors_int[p_idx]] += 1

    max_spots = max(len(s) for s in point_to_spots_list)
    p2s_arr = np.full((total_points, max_spots), -1, dtype=np.int32)
    for i, lst in enumerate(point_to_spots_list):
        for j, val in enumerate(lst):
            p2s_arr[i, j] = val

    pairs_list, targets_list, is_advanced_list, adv_targets_list = [], [], [], []
    for (nA, nB), target in target_Qs.items():
        pairs_list.append([n2i[nA], n2i[nB]])
        targets_list.append(target)
        is_advanced_list.append(False)
        adv_targets_list.append([UNSET] * NUM_N_BINS)

    for (nA, nB), per_n_targets in advanced_target_Qs.items():
        pairs_list.append([n2i[nA], n2i[nB]])
        targets_list.append(0.0)
        is_advanced_list.append(True)
        row = [UNSET] * NUM_N_BINS
        for n_val, target_q in enumerate(per_n_targets):
            if target_q is not None:
                row[n_val] = float(target_q)
        adv_targets_list.append(row)

    num_colors = len(name_list)
    has_dist_target_arr = np.zeros(num_colors, dtype=np.bool_)
    dist_targets_arr = np.full((num_colors, NUM_N_BINS), UNSET, dtype=np.float64)
    for name, per_n_targets in distribution_targets.items():
        c = n2i[name]
        has_dist_target_arr[c] = True
        for n_val, target_p in enumerate(per_n_targets):
            if target_p is not None:
                dist_targets_arr[c, n_val] = float(target_p)

    return {
        'coords': coords, 'spot_centers': coords, 'colors_int': colors_int,
        'spot_counts': spot_counts, 'p2s_arr': p2s_arr,
        'pairs_arr': np.array(pairs_list, dtype=np.int32),
        'targets_arr': np.array(targets_list, dtype=np.float64),
        'is_advanced_arr': np.array(is_advanced_list, dtype=np.bool_),
        'adv_targets_arr': np.array(adv_targets_list, dtype=np.float64),
        'has_dist_target_arr': has_dist_target_arr, 'dist_targets_arr': dist_targets_arr,
        'num_colors': num_colors, 'num_pairs': len(pairs_list), 'X_actual': X_actual,
    }
    
def run_mcars_math(n, name_list, use_background, ratios, radius, target_Qs, iterations, initial_temp, final_temp, advanced_target_Qs=None, distribution_targets=None, seed=None):
    if advanced_target_Qs is None:
        advanced_target_Qs = {}
    if distribution_targets is None:
        distribution_targets = {}
    if seed is None:
        seed_value = random.randint(0, 2**31 - 1) # Gives a randomized value for the seed between 0 and the max number in 32 bit space
    else:
        seed_value = int(seed)  # A given seed reproduces a previous run exactly (same parameters, same seed)
    print(f"Using seed: {seed_value}")

    setup = build_simulation_setup(n, name_list, ratios, radius, target_Qs, advanced_target_Qs, distribution_targets, seed=seed_value)
    coords = setup['coords']
    spot_centers = setup['spot_centers']
    colors_int = setup['colors_int']
    spot_counts = setup['spot_counts']
    p2s_arr = setup['p2s_arr']
    pairs_arr = setup['pairs_arr']
    targets_arr = setup['targets_arr']
    is_advanced_arr = setup['is_advanced_arr']
    adv_targets_arr = setup['adv_targets_arr']
    has_dist_target_arr = setup['has_dist_target_arr']
    dist_targets_arr = setup['dist_targets_arr']
    num_colors = setup['num_colors']
    num_pairs = setup['num_pairs']
    X_actual = setup['X_actual']

    n2i = {name: i for i, name in enumerate(name_list)}  # still needed below, for sim_stats etc.
    dynamic_cooling = (final_temp / initial_temp) ** (1.0 / iterations)

    colors_int, spot_counts, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_counts, h_adv_qs = fast_anneal_loop(
        colors_int, spot_counts, p2s_arr, pairs_arr, targets_arr,
        iterations, initial_temp, dynamic_cooling, num_colors,
        is_advanced_arr, adv_targets_arr, has_dist_target_arr, dist_targets_arr, seed_value)

    swap_stats = {
        'accepted_good': int(swap_counts[0]),
        'accepted_bad': int(swap_counts[1]),
        'rejected': int(swap_counts[2]),
        'skipped': int(swap_counts[3])}

    final_loss, final_qs = calc_q_from_totals(
        np.sum(spot_counts, axis=0),
        np.array([np.sum(spot_counts[spot_counts[:, p[1]] > 0, p[0]]) for p in pairs_arr]),
        np.array([np.sum(spot_counts[:, p[1]] > 0) for p in pairs_arr]),
        pairs_arr, targets_arr, is_advanced_arr, X_actual)

    final_adv_sum_A, final_adv_count_N = init_advanced_bins(spot_counts, pairs_arr, is_advanced_arr, num_pairs)
    final_adv_achieved = calc_advanced_achieved(final_adv_sum_A, final_adv_count_N, np.sum(spot_counts, axis=0), 
                        pairs_arr, adv_targets_arr, is_advanced_arr, num_pairs, X_actual)

    sim_stats = []
    for i, ((nA, nB), target) in enumerate(target_Qs.items()):
        iA, iB = n2i[nA], n2i[nB]
        yA = np.mean(spot_counts[:, iA])
        mask_B = spot_counts[:, iB] > 0
        yA_in_B = np.mean(spot_counts[mask_B, iA]) if np.sum(mask_B) > 0 else 0.0

        sim_stats.append({
            'spA': nA, 'spB': nB, 'yA': yA, 'yA_in_B': yA_in_B,
            'target_q': target, 'achieved_q': final_qs[i]
        })
        
    # One entry per advanced pair: which N's were specified, and the target/achieved Q at each. Mirrors the sim_stats loop above
    adv_sim_stats = []
    num_standard = len(target_Qs)
    for offset, (nA, nB) in enumerate(advanced_target_Qs.keys()):
        i = num_standard + offset
        per_n = []
        for n_val in range(NUM_N_BINS):
            target_q = adv_targets_arr[i, n_val]
            if target_q != UNSET:
                per_n.append({'N': n_val, 'target_q': target_q, 'achieved_q': final_adv_achieved[i, n_val]})
        adv_sim_stats.append({'spA': nA, 'spB': nB, 'per_n': per_n, 'standard_style_q': final_qs[i]})

    final_dist_count_N = init_distribution_bins(spot_counts, has_dist_target_arr, num_colors)
    final_dist_achieved = calc_distribution_achieved(final_dist_count_N, num_colors, X_actual)

    dist_sim_stats = []
    for name, per_n_targets in distribution_targets.items():
        c = n2i[name]
        per_n = []
        for n_val in range(NUM_N_BINS):
            target_p = dist_targets_arr[c, n_val]
            if target_p != UNSET:
                per_n.append({'N': n_val, 'target_p': target_p, 'achieved_p': final_dist_achieved[c, n_val]})
        dist_sim_stats.append({'species': name, 'per_n': per_n})
        
    return spot_counts, final_qs, sim_stats, coords, colors_int, spot_centers, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_stats, adv_sim_stats, h_adv_qs, dist_sim_stats, seed_value

def estimate_temperature_range(n, name_list, ratios, radius, target_Qs, advanced_target_Qs=None, distribution_targets=None, num_samples=2000): #Does actual swaps which are rolled back afterwards, to set the T scale
    if advanced_target_Qs is None:
        advanced_target_Qs = {}
    if distribution_targets is None:
        distribution_targets = {}

    seed_value = random.randint(0, 2**31 - 1)
    setup = build_simulation_setup(n, name_list, ratios, radius, target_Qs, advanced_target_Qs, distribution_targets, seed=seed_value)

    deltas = sample_delta_loss(
        setup['colors_int'], setup['spot_counts'], setup['p2s_arr'], setup['pairs_arr'], setup['targets_arr'],
        setup['num_colors'], setup['is_advanced_arr'], setup['adv_targets_arr'],
        setup['has_dist_target_arr'], setup['dist_targets_arr'], num_samples, seed_value,)

    uphill = deltas[deltas > 0]
    if len(uphill) == 0:
        uphill = np.abs(deltas[deltas != 0])  # Very sparse setups may have no uphill samples, this leads to the error
    if len(uphill) == 0:
        raise RuntimeError("Every sampled swap had zero effect on the loss — check that species ratios and targets actually produce distinguishable swaps.")

    typical_scale = np.median(uphill)
    initial_temp = typical_scale * 10.0  # Gives 90% probability at the first step
    final_temp = initial_temp * 1e-6     # Makes swaps at the end of the simulation practically impossible. 

    return initial_temp, final_temp

# Uncached math
def generate_mcars_plots(raw_data, n, dot_size, color_list, name_list, use_background, target_Qs, heatmap_cmap='inferno', global_fontsize=12, advanced_target_Qs=None, distribution_targets=None):
    if advanced_target_Qs is None:
        advanced_target_Qs = {}
    if distribution_targets is None:
        distribution_targets = {}
    spot_counts, final_qs, sim_stats, coords, colors_int, spot_centers, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_stats, adv_sim_stats, h_adv_qs, dist_sim_stats = raw_data[:15]  # Unpack the raw math from memory (index 15 is the seed)
    total_probes = spot_counts.shape[0]

    plt.rcParams.update({'font.size': global_fontsize, 'figure.dpi': 250})
    n2i = {name: i for i, name in enumerate(name_list)}
    i2c = {i: c for i, c in enumerate(color_list)}

    # Panel 1: Surface
    fig_surface, ax_surf = plt.subplots(figsize=(12, 10.392))
    ax_surf.set_facecolor('#FFFFFF')

    mask_ions = colors_int != 0 if use_background else np.ones_like(colors_int, dtype=bool)
    if use_background:
        mask_bg = colors_int == 0
        ax_surf.scatter(coords[mask_bg, 0], coords[mask_bg, 1], c=color_list[0], s=dot_size, edgecolors='none')

    ax_surf.scatter(coords[mask_ions, 0], coords[mask_ions, 1], c=[i2c[i] for i in colors_int[mask_ions]], s=dot_size, edgecolors='none')
    ax_surf.set_xlim(-1, n + 1)
    ax_surf.set_ylim(-1, (n * 0.866) + 1)
    ax_surf.axis('off')
    ax_surf.set_aspect('equal')
    fig_surface.tight_layout()

    # Calculate local Qs
    local_qs = {}
    for (nA, nB) in target_Qs.keys(): # If both A and B have an active ion pair
        iA, iB = n2i[nA], n2i[nB]
        yA = np.mean(spot_counts[:, iA]) # Does A even exist?
        mask_B = spot_counts[:, iB] > 0 # mask_B contains all neighborhoods that contain B 

        if yA > 0: # Does this neighborhood contain any A?
            q_vals = spot_counts[mask_B, iA] / yA # Then calculate Q here
        else: # if not
            q_vals = np.zeros(np.sum(mask_B)) # Q=0
        local_qs[(nA, nB)] = (q_vals, mask_B) # Update local_qs with that value

    # One mask per specified N ("B present exactly N times")
    local_qs_advanced = {}
    for (nA, nB), per_n_targets in advanced_target_Qs.items():
        iA, iB = n2i[nA], n2i[nB]
        yA = np.mean(spot_counts[:, iA])
        for n_val, target_q in enumerate(per_n_targets):
            if target_q is None:
                continue
            mask_N = spot_counts[:, iB] == n_val
            if yA > 0:
                q_vals = spot_counts[mask_N, iA] / yA
            else:
                q_vals = np.zeros(np.sum(mask_N))
            local_qs_advanced[(nA, nB, n_val)] = (q_vals, mask_N)

    
    # Panel 2: Probability Distributions
    fig_prob, ax_prob = plt.subplots(figsize=(10, 6))
    for idx, color in enumerate(color_list):
        u, f = np.unique(spot_counts[:, idx], return_counts=True)
        ax_prob.plot(u, f / total_probes, marker='o', color=color, label=f"{name_list[idx]}")
    for name, per_n_targets in distribution_targets.items():
        idx = n2i[name]
        target_ns = [n_val for n_val, p in enumerate(per_n_targets) if p is not None]
        target_ps = [p for p in per_n_targets if p is not None]
        if target_ns:
            ax_prob.scatter(target_ns, target_ps, marker='x', color=color_list[idx], s=80, zorder=5, label=f"{name} target")

    ax_prob.set_yscale('log')
    ax_prob.set_xlabel("N")
    ax_prob.set_ylabel("P(N)")
    ax_prob.legend()
    fig_prob.tight_layout()

    # Panel 3: History and Temperature
    skip = max(1, len(h_steps) // 1000)
    fig_loss, ax_loss = plt.subplots(figsize=(10, 6))
    ax_loss.plot(h_steps[::skip], h_losses[::skip], color='royalblue', linewidth=2, label="Total Loss")
    ax_loss.set_yscale('log')
    ax_loss.set_xlabel("Annealing Step")
    ax_loss.set_ylabel("Total Loss", color='royalblue', weight='bold')
    ax_loss.tick_params(axis='y', labelcolor='royalblue')

    ax_temp = ax_loss.twinx()
    ax_temp.plot(h_steps[::skip], h_temps[::skip], color='darkorange', alpha=0.7, label="Temperature")
    ax_temp.set_yscale('log')
    ax_temp.set_ylabel("Temperature", color='darkorange', weight='bold')
    ax_temp.tick_params(axis='y', labelcolor='darkorange')

    lines_1, labels_1 = ax_loss.get_legend_handles_labels()
    lines_2, labels_2 = ax_temp.get_legend_handles_labels()
    ax_loss.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)

    fig_loss.tight_layout()

    def _draw_one_heatmap(q_vals, mask, title):

        fig_hm, ax_hm = plt.subplots(figsize=(12, 10.392))

        if len(q_vals) > 0:
            valid_qs = q_vals[q_vals > 0]
            if len(valid_qs) > 0:
                q_max = np.percentile(valid_qs, 99)
                q_min = np.percentile(valid_qs, 1)
            else:
                q_max, q_min = 2.0, 0.5
        else:
            q_max, q_min = 2.0, 0.5

        if heatmap_cmap in diverging_maps:
            max_deviation = max(q_max, 1.0 / q_min if q_min > 0 else 10.0)
            dynamic_norm = mcolors.Normalize(vmin=(1.0 / max_deviation), vmax=max_deviation)
        else:
            dynamic_norm = mcolors.Normalize(vmin=0.1, vmax=q_max if q_max > 0.1 else 1.0)

        sc = ax_hm.scatter(
            spot_centers[mask, 0], spot_centers[mask, 1], c=q_vals,
            cmap=heatmap_cmap, s=dot_size, edgecolors='none', norm=dynamic_norm)

        ax_hm.set_xlim(-1, n + 1)
        ax_hm.set_ylim(-1, (n * 0.866) + 1)
        ax_hm.set_aspect('equal')
        ax_hm.set_title(title)

        divider = make_axes_locatable(ax_hm)
        cax = divider.append_axes("right", size="4%", pad=0.1)
        plt.colorbar(sc, cax=cax, label=title)
        ax_hm.axis('off')
        fig_hm.tight_layout()
        return fig_hm

    # Panel 4: Heatmaps
    heatmap_figs = []
    diverging_maps = ["RdBu_r", "coolwarm", "seismic", "bwr"]

    for (nA, nB) in target_Qs.keys():
        q_vals, mask_B = local_qs[(nA, nB)]
        title = f'Local Q({nA}|{nB})'
        heatmap_figs.append((title, _draw_one_heatmap(q_vals, mask_B, title)))

    for (nA, nB, n_val), (q_vals, mask_N) in local_qs_advanced.items():
        title = f'Local Q({nA}|{nB}, N={n_val})'
        heatmap_figs.append((title, _draw_one_heatmap(q_vals, mask_N, title)))

    # Panel 5: Q distributions
    fig_q_dist, ax_q_dist = plt.subplots(figsize=(10, 6))

    for (nA, nB), (q_vals, mask_B) in local_qs.items():
        iA, iB = n2i[nA], n2i[nB]
        if len(q_vals) > 0:
            min_q = math.floor(np.min(q_vals) * 20) / 20
            max_val = min(50.0, np.max(q_vals))
            max_q = math.ceil(max_val * 20) / 20
            bins = np.arange(min_q, max_q + 0.05, 0.05)
            weights = np.ones_like(q_vals) / len(q_vals)  # Calculate weights to show relative probability
            ax_q_dist.hist(q_vals, bins=bins, weights=weights, histtype='step', linewidth=2, color=color_list[iA], label=f"Q({nA}|{nB})")  # Use the color of Species A for the histogram line/step

    for (nA, nB, n_val), (q_vals, mask_N) in local_qs_advanced.items():
        iA = n2i[nA]
        if len(q_vals) > 0:
            min_q = math.floor(np.min(q_vals) * 20) / 20
            max_val = min(50.0, np.max(q_vals))
            max_q = math.ceil(max_val * 20) / 20
            bins = np.arange(min_q, max_q + 0.05, 0.05)
            weights = np.ones_like(q_vals) / len(q_vals)
            ax_q_dist.hist(q_vals, bins=bins, weights=weights, histtype='step', linewidth=2, color=color_list[iA], label=f"Q({nA}|{nB}, N={n_val})")
    
    ax_q_dist.set_xlabel("Local Q Value")
    ax_q_dist.set_ylabel("Probability")
    ax_q_dist.grid(True, alpha=0.5)
    ax_q_dist.legend()
    fig_q_dist.tight_layout()

    # Panel 6: History
    skip = max(1, len(h_steps) // 1000)  # Skip several steps to reduce time to render
    fig_history, ax_q = plt.subplots(figsize=(10, 6))

    for idx, (nA, nB) in enumerate(target_Qs.keys()):
        iA = n2i[nA]
        ax_q.plot(h_steps[::skip], h_qs[::skip, idx], color=color_list[iA], linestyle='-', alpha=0.7, linewidth=1.5, label=f"Achieved Q({nA}|{nB})")  # Plot the achieved Q trajectory
        target_val = target_Qs[(nA, nB)]  # Plot a faint horizontal dotted line for the actual Target Q
        ax_q.axhline(target_val, color=color_list[iA], linestyle=':', alpha=0.8, label=f"Target Q({nA}|{nB})")

    ax_q.set_xlabel("Annealing Step")
    ax_q.set_ylabel("Q Value", weight='bold')

    # Legend belongs to the Q history axes (it was previously drawn onto the loss figure by mistake)
    handles, labels = ax_q.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))  # Prevent duplicate legend entries if multiple targets exist
    ax_q.legend(by_label.values(), by_label.keys(), loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)

    fig_history.tight_layout()

    # Panel 7: Advanced Q History
    fig_adv_history = None
    if local_qs_advanced:
        fig_adv_history, ax_adv = plt.subplots(figsize=(10, 6))

        num_standard = len(target_Qs)
        pair_index_by_name = {(nA, nB): num_standard + offset
                               for offset, (nA, nB) in enumerate(advanced_target_Qs.keys())}

        for (nA, nB, n_val) in local_qs_advanced.keys():
            iA = n2i[nA]
            pair_idx = pair_index_by_name[(nA, nB)]
            target_q = advanced_target_Qs[(nA, nB)][n_val]
            line, = ax_adv.plot(h_steps[::skip], h_adv_qs[::skip, pair_idx, n_val], linestyle='-', alpha=0.7, linewidth=1.5, label=f"Achieved Q({nA}|{nB}, N={n_val})")
            ax_adv.axhline(target_q, color=line.get_color(), linestyle=':', alpha=0.8, label=f"Target Q({nA}|{nB}, N={n_val})") # Dotted line to show target value

        ax_adv.set_xlabel("Annealing Step")
        ax_adv.set_ylabel("Advanced Q Value", weight='bold')
        handles, labels = ax_adv.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax_adv.legend(by_label.values(), by_label.keys(), loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
        fig_adv_history.tight_layout()

    return fig_surface, fig_prob, fig_loss, heatmap_figs, local_qs, fig_q_dist, fig_history, local_qs_advanced, fig_adv_history