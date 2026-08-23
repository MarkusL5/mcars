import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import math
import random
from numba import njit
import streamlit as st
import matplotlib
matplotlib.use('Agg') # Forces the fast, C++ rendering backend
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable

@njit
def calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, X):
    loss = 0.0 # Total loss 0 at the beginning
    num_pairs = len(pairs) # Holds Q pairs as defined by the user
    q_vals = np.zeros(num_pairs, dtype=np.float64) # Fills the q values with 0 at the start
    
    for i in range(num_pairs): # Iterates through all pairs
        cA = pairs[i, 0] # cA is the first one in that list
        cB = pairs[i, 1] # cB is the second one
        target = targets[i] # Defines the target Q value of pair i
        
        yA = global_sums[cA] / X # Defines the global yield of cA
        
        if count_B[i] == 0 or yA == 0: # safety check to avoid division by 0
            q_val = 0.0 # make Q=0 if there is no B or A
        else:
            local_mean = sum_A_in_B[i] / count_B[i] # Otherwise calculate the conditional yield
            q_val = local_mean / yA # And calculate Q

        
        q_vals[i] = q_val # Applies the calculated Q to the complete list of Qs
        loss += (q_val - target)**2 # Calculates loss
        
    return loss, q_vals

@njit
def fast_anneal_loop(colors_int, spot_counts, p2s, pairs, targets, iterations, temp, cooling, num_colors):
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
    
    total_points = len(colors_int) # Amount of defined species
    X = spot_counts.shape[0] # X is now every single spot
    num_pairs = len(pairs) # Amount of defined Qs
    
    # 1. Initial sampling at step 0
    global_sums = np.zeros(num_colors, dtype=np.float64) # creates arrays of all ion yields
    sum_A_in_B = np.zeros(num_pairs, dtype=np.float64) # The same for conditional yields
    count_B = np.zeros(num_pairs, dtype=np.int32) # How many samples (spectra) contain B
    
    for s in range(X): # Probes the entire grid, spot by spot
        for c in range(num_colors): # And adds all detected species (colors) to the list
            global_sums[c] += spot_counts[s, c]
        for i in range(num_pairs): # Now checks if any sample has ion B (for each Q pair) in it and then increases the B count by 1
            cA = pairs[i, 0]
            cB = pairs[i, 1]
            if spot_counts[s, cB] > 0: # If a spot has B
                count_B[i] += 1 # Increase counter of B
                sum_A_in_B[i] += spot_counts[s, cA] # Also increase A in B when B is detected
                
    curr_loss, curr_qs = calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, X) # Calculate Q from these lists (with the function above)

    # 2. Setup History
    log_interval = max(10000, iterations // 2000)
    log_size = iterations // log_interval
    history_steps = np.zeros(log_size, dtype=np.int64) # Create lists for all the logs and fill them with 0
    history_losses = np.zeros(log_size, dtype=np.float64)
    history_temps = np.zeros(log_size, dtype=np.float64)
    history_swaps = np.zeros((log_size, 4), dtype=np.int64)
    history_qs = np.zeros((log_size, num_pairs), dtype=np.float64)
    log_idx = 0
    
    affected_spots = np.empty(p2s.shape[1] * 2, dtype=np.int32) # Defines an empty array for the spots that will swap at each step
    
    for step in range(iterations):
        if step % log_interval == 0 and log_idx < log_size: # Enters the loop if step % log interval is 0. And then logs all the data
            history_steps[log_idx] = step
            history_losses[log_idx] = curr_loss
            history_temps[log_idx] = temp
            for q_i in range(num_pairs):
                history_qs[log_idx, q_i] = curr_qs[q_i]
            # Calculate good, bad, rejected and skipped steps for the past X steps
            history_swaps[log_idx, 0] = count_acc_good - last_acc_good
            history_swaps[log_idx, 1] = count_acc_bad - last_acc_bad
            history_swaps[log_idx, 2] = count_rejected - last_rejected
            history_swaps[log_idx, 3] = count_skipped - last_skipped
            # Update the lists
            last_acc_good = count_acc_good
            last_acc_bad = count_acc_bad
            last_rejected = count_rejected
            last_skipped = count_skipped
            
            log_idx += 1
            
        p1 = random.randint(0, total_points - 1) # Choose a random spot to swap
        p2 = random.randint(0, total_points - 1) # With another random spot
        c1 = colors_int[p1] # Check the color(species) of p1
        c2 = colors_int[p2] # and p2
        
        if c1 == c2:
            count_skipped += 1
            temp *= cooling
            continue
            
        # Snapshot the memory so I can go back to a previous state in case a swap is rejected
        old_global_sums = global_sums.copy()
        old_sum_A_in_B = sum_A_in_B.copy()
        old_count_B = count_B.copy()
        
        # 3. Gather all spots touched by p1 or p2
        idx = 0
        for i in range(p2s.shape[1]): # Check the columns of matrix p2s
            s_idx1 = p2s[p1, i] # p1 is the randomly swapped spot from earlier (gets the row), i is the column we iterate over
            if s_idx1 != -1: # it says -1 in p2s if a certain probe radius does not contain an ion. So this checks if a certain probe detected ion p1
                affected_spots[idx] = s_idx1 # add the index of that ion to the list of affected probes by the swap
                idx += 1
            s_idx2 = p2s[p2, i]
            if s_idx2 != -1: # the same for p2, the second swapped ion
                affected_spots[idx] = s_idx2
                idx += 1
        num_affected = idx # total number of affected probes
        
        # 4. Remove the old states of the affected probes
        for i in range(num_affected): # for all affected probes...
            s_idx = affected_spots[i]
            is_duplicate = False # ...unless they are a duplicate and have already been processed...
            for k in range(i): # ...(which we check here)...
                if affected_spots[k] == s_idx:
                    is_duplicate = True
                    break
            if is_duplicate: continue
            
            for c in range(num_colors):
                global_sums[c] -= spot_counts[s_idx, c] # ... remove them from the list of counts
            for j in range(num_pairs): # Then go through all Q pairs
                cA = pairs[j, 0]
                cB = pairs[j, 1]
                if spot_counts[s_idx, cB] > 0: # If there is a B in that probe
                    count_B[j] -= 1 # deduce that B probe from the total
                    sum_A_in_B[j] -= spot_counts[s_idx, cA] # And also all As from the conditional yields
                    
        # 5. Apply the physical swap
        for i in range(p2s.shape[1]): # Go through all columns of p2s
            s_idx = p2s[p1, i] # find the ID of all spots
            if s_idx != -1: # if it is a probe that covers the swapped spot
                spot_counts[s_idx, c1] -= 1 # reduce one c1 color from there
                spot_counts[s_idx, c2] += 1 # and add one c2 color
            s_idx = p2s[p2, i] # then the same for p2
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
            if is_duplicate: continue
            
            for c in range(num_colors):
                global_sums[c] += spot_counts[s_idx, c]
            for j in range(num_pairs):
                cA = pairs[j, 0]
                cB = pairs[j, 1]
                if spot_counts[s_idx, cB] > 0:
                    count_B[j] += 1
                    sum_A_in_B[j] += spot_counts[s_idx, cA]
                    
        new_loss, new_qs = calc_q_from_totals(global_sums, sum_A_in_B, count_B, pairs, targets, X) # Calculate new loss
        
        # Metropolis-Hastings accept or reject
        if new_loss < curr_loss: 
            # Accepted: Good Swap (Decreased Loss)
            colors_int[p1] = c2 
            colors_int[p2] = c1 
            curr_loss = new_loss 
            curr_qs = new_qs 
            count_acc_good += 1
        elif new_loss > curr_loss and math.exp(-(new_loss - curr_loss) / temp) > random.random():
            # Accepted: Bad Swap (Thermal Jump)
            colors_int[p1] = c2 
            colors_int[p2] = c1 
            curr_loss = new_loss 
            curr_qs = new_qs 
            count_acc_bad += 1
        else:
            # Rejected: Failed Metropolis
            count_rejected += 1
            for i in range(p2s.shape[1]): # same loop as in 5 but inverse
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
            
        temp *= cooling # apply cooling

    swap_counts = np.array([count_acc_good, count_acc_bad, count_rejected, count_skipped], dtype=np.int64)
        
    return colors_int, spot_counts, history_steps[:log_idx], history_losses[:log_idx], history_temps[:log_idx], history_qs[:log_idx], history_swaps[:log_idx], swap_counts


# Cached Math engine
@st.cache_data(show_spinner=False)
def run_mcars_math(n, name_list, use_background, ratios, radius, target_Qs, iterations, initial_temp, final_temp):
    x, y = np.meshgrid(np.arange(n), np.arange(n)) # Define grid with NxN dimensions
    xx, yy = x.astype(float), y.astype(float)
    xx[::2] += 0.5; yy *= np.sqrt(3)/2 #shift every other row by half a diameter
    coords = np.column_stack((xx.flatten(), yy.flatten()))
    total_points = len(coords)
    
    n2i = {name: i for i, name in enumerate(name_list)}
    
    final_ratios = np.array(ratios) / sum(ratios)
    counts = np.floor(final_ratios * total_points).astype(int)
    while counts.sum() < total_points: counts[np.argmax(final_ratios)] += 1
    
    colors_int = np.zeros(total_points, dtype=int)
    cursor = 0
    for i, count in enumerate(counts):
        colors_int[cursor:cursor+count] = i; cursor += count
    np.random.shuffle(colors_int)

    # Periodic Boundary Conditions
    box_width = float(n)
    box_height = float(n * (np.sqrt(3) / 2))
    tree = cKDTree(coords, boxsize=[box_width, box_height])
    
    spot_centers = coords 
    X_actual = total_points 
    
    spots = tree.query_ball_point(spot_centers, r=radius)
    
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

    pairs_list, targets_list = [], []
    for (nA, nB), target in target_Qs.items():
        pairs_list.append([n2i[nA], n2i[nB]])
        targets_list.append(target)
    pairs_arr = np.array(pairs_list, dtype=np.int32)
    targets_arr = np.array(targets_list, dtype=np.float64)

    dynamic_cooling = (final_temp / initial_temp) ** (1.0 / iterations)
    num_colors = len(name_list)
    
    colors_int, spot_counts, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_counts = fast_anneal_loop(
        colors_int, spot_counts, p2s_arr, pairs_arr, targets_arr, 
        iterations, initial_temp, dynamic_cooling, num_colors)

    swap_stats = {
        'accepted_good': int(swap_counts[0]),
        'accepted_bad': int(swap_counts[1]),
        'rejected': int(swap_counts[2]),
        'skipped': int(swap_counts[3])}
    
    final_loss, final_qs = calc_q_from_totals(
        np.sum(spot_counts, axis=0), 
        np.array([np.sum(spot_counts[spot_counts[:, p[1]] > 0, p[0]]) for p in pairs_arr]), 
        np.array([np.sum(spot_counts[:, p[1]] > 0) for p in pairs_arr]), 
        pairs_arr, targets_arr, X_actual)
    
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

    return spot_counts, final_qs, sim_stats, coords, colors_int, spot_centers, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_stats

# Uncached math
def generate_mcars_plots(raw_data, n, dot_size, color_list, name_list, use_background, target_Qs, heatmap_cmap='inferno', global_fontsize=12):
    spot_counts, final_qs, sim_stats, coords, colors_int, spot_centers, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_stats = raw_data # Unpack the raw math from memory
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
    for (nA, nB) in target_Qs.keys():
        iA, iB = n2i[nA], n2i[nB]
        yA = np.mean(spot_counts[:, iA])
        mean_B = np.mean(spot_counts[:, iB])
        mask_B = spot_counts[:, iB] > 0
        
        if yA > 0 and mean_B > 0:
            q_vals = (spot_counts[mask_B, iA] * spot_counts[mask_B, iB]) / mean_B / yA
        else:
            q_vals = np.zeros(np.sum(mask_B))
        local_qs[(nA, nB)] = (q_vals, mask_B)

    # Panel 2: Probability Distributions
    fig_prob, ax_prob = plt.subplots(figsize=(10, 6))
    for idx, color in enumerate(color_list):
        u, f = np.unique(spot_counts[:, idx], return_counts=True)
        ax_prob.plot(u, f/total_probes, marker='o', color=color, label=f"{name_list[idx]}")
            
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

    # Panel 4: Heatmaps
    heatmap_figs = []
    
    # Define list of diverging colormaps
    diverging_maps = ["RdBu_r", "coolwarm", "seismic", "bwr"]
    
    for (nA, nB) in target_Qs.keys():
        iA, iB = n2i[nA], n2i[nB]
        fig_hm, ax_hm = plt.subplots(figsize=(12, 10.392))
        q_vals, mask_B = local_qs[(nA, nB)]
        
        if len(q_vals) > 0:
            # Filter zeros to avoid log errors
            valid_qs = q_vals[q_vals > 0] 
            if len(valid_qs) > 0:
                # Use percentiles to ignore freak spikes
                q_max = np.percentile(valid_qs, 99) 
                q_min = np.percentile(valid_qs, 1)  
            else:
                q_max, q_min = 2.0, 0.5
        else:
            q_max, q_min = 2.0, 0.5

        # Dynamic Normalization
        if heatmap_cmap in diverging_maps:
            # Find which deviation is physically larger: aggregation or segregation
            max_deviation = max(q_max, 1.0 / q_min if q_min > 0 else 10.0)
            
            # Force perfect reciprocal limits so 1.0 is the exact geometric center
            dynamic_norm = mcolors.LogNorm(vmin=(1.0 / max_deviation), vmax=max_deviation)
        else:
            # Standard log scale for sequential colormaps
            dynamic_norm = mcolors.LogNorm(vmin=0.1, vmax=q_max if q_max > 0.1 else 1.0)
            
        sc = ax_hm.scatter(
            spot_centers[mask_B, 0], 
            spot_centers[mask_B, 1], 
            c=q_vals, 
            cmap=heatmap_cmap, 
            s=dot_size, 
            edgecolors='none', 
            norm=dynamic_norm
        )
        
        ax_hm.set_xlim(-1, n + 1)
        ax_hm.set_ylim(-1, (n * 0.866) + 1)
        ax_hm.set_aspect('equal')

        divider = make_axes_locatable(ax_hm)
        cax = divider.append_axes("right", size="4%", pad=0.1)
        
        plt.colorbar(sc, cax=cax, label=f'Local Q({nA}|{nB})')
        ax_hm.axis('off')
        fig_hm.tight_layout()
        heatmap_figs.append(fig_hm)

    # Panel 5: Q distributions
    fig_q_dist, ax_q_dist = plt.subplots(figsize=(10, 6))
    
    for (nA, nB), (q_vals, mask_B) in local_qs.items():
        iA, iB = n2i[nA], n2i[nB]
        if len(q_vals) > 0:
            min_q = math.floor(np.min(q_vals) * 20) / 20
            max_val = min(50.0, np.max(q_vals)) 
            max_q = math.ceil(max_val * 20) / 20
            bins = np.arange(min_q, max_q + 0.05, 0.05)
        
            weights = np.ones_like(q_vals) / len(q_vals) # Calculate weights to show relative probability
            
            ax_q_dist.hist(q_vals, bins=bins, weights=weights, histtype='step', linewidth=2, color=color_list[iA], label=f"Q({nA}|{nB})") # Use the color of Species A for the histogram line/step
                
    ax_q_dist.set_xlabel("Local Q Value")
    ax_q_dist.set_ylabel("Probability")
    ax_q_dist.grid(True, linestyle="--", alpha=0.5)
    ax_q_dist.legend()
    fig_q_dist.tight_layout()

    # Panel 6: History
    skip = max(1, len(h_steps) // 1000) # Skip several steps to reduce time to render
    fig_history, ax_loss = plt.subplots(figsize=(10, 6))
    
    # Plot Total Loss on the primary Y-axis
    ax_loss.plot(h_steps[::skip], h_losses[::skip], color='royalblue', linewidth=2, label="Total Loss")
    ax_loss.set_xlabel("Annealing Step")
    ax_loss.set_ylabel("Total Loss", color='royalblue', weight='bold')
    ax_loss.tick_params(axis='y', labelcolor='royalblue')
    
    # Create secondary Y-axis for the Q values
    ax_q = ax_loss.twinx()
    for idx, (nA, nB) in enumerate(target_Qs.keys()):
        iA = n2i[nA]
        ax_q.plot(h_steps[::skip], h_qs[::skip, idx], color=color_list[iA], linestyle='-', alpha=0.7, linewidth=1.5, label=f"Achieved Q({nA}|{nB})") # Plot the achieved Q trajectory
        target_val = target_Qs[(nA, nB)]        # Plot a faint horizontal dotted line for the actual Target Q
        ax_q.axhline(target_val, color=color_list[iA], linestyle=':', alpha=0.8, label=f"Target Q({nA}|{nB})")

    ax_q.set_ylabel("Q Value", weight='bold')
    
    # Combine legends from both axes
    lines_1, labels_1 = ax_loss.get_legend_handles_labels()
    lines_2, labels_2 = ax_q.get_legend_handles_labels()
    
    # Prevent duplicate legend entries if multiple targets exist
    by_label = dict(zip(labels_1 + labels_2, lines_1 + lines_2))
    ax_loss.legend(by_label.values(), by_label.keys(), loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    
    fig_history.tight_layout()

    return fig_surface, fig_prob, fig_loss, heatmap_figs, local_qs, fig_q_dist, fig_history