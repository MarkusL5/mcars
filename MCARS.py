import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import io
from MCARS_engine import run_mcars_math
from MCARS_engine import generate_mcars_plots
import json
import zipfile
import pandas as pd
import math
import time
import matplotlib
matplotlib.use('Agg') # Forces the fast, C++ rendering backend
import matplotlib.pyplot as plt

## Dashboard left side
# Sets up the page, gives a header and short text for the tab. Wide layout is better for multiple graphs
st.set_page_config(page_title="MCARS Simulator", layout="wide")
st.title("MCARS")
st.subheader("Monte Carlo Annealing for the Reconstruction of Surfaces, version 2.1")

st.sidebar.header("📂 Load Configuration")
uploaded_file = st.sidebar.file_uploader("Upload mcars_parameters.json", type=["json"])

# Display file upload button if there is no data yet, also check if this exact data has already been simulated
if uploaded_file is not None:
    if st.session_state.get('last_loaded_file') != uploaded_file.name:
        params = json.load(uploaded_file)
        st.session_state.species_list = params.get("species", []) # Create the species list from the upload file
        st.session_state.target_qs = params.get("targets", []) # Create the Q lists from the upload file
        st.session_state.last_loaded_file = uploaded_file.name # Make sure it doesn't loop through uploading this file
        st.rerun() # Force a refresh to draw the new lists
        
st.sidebar.subheader("Export Preference")

# Filetype preference
use_pdf = st.sidebar.toggle(
    label="Export filetype", 
    value=True,
    help="PDF is best for LaTeX and infinite zoom capability. PNG is best for Microsoft Office.")

if use_pdf:
    st.sidebar.markdown("**PDF** (High-Res Vector Graphic)")
else:
    st.sidebar.markdown("**PNG** (Standard Image Format)")

plot_format = "pdf" if use_pdf else "png" # Sets the output file format to pdf is the toggle is on (on the right)

st.sidebar.markdown("---")

# Asks streamlit if it already has a species_list, target_qs or sim_results. If no (on the first run), these are defined 
if 'species_list' not in st.session_state:
    st.session_state.species_list = [
        {'name': 'Background', 'color': '#D3D3D3', 'ratio': 1, 'include': False}]

if 'target_qs' not in st.session_state:
    st.session_state.target_qs = []

if 'sim_results' not in st.session_state:
    st.session_state.sim_results = None

st.sidebar.header("Species Manager")

# Allows the addition of ions into the simulation with a specific color and ratio
with st.sidebar.form("add_species_form"):
    st.write("Add new species:")
    col_name, col_color = st.columns([4, 1]) # Add the name and the color in one column with a horizontal ratio of 4:1, the name takes up 80% of the space
    with col_name:
        new_name = st.text_input("Name", placeholder="New Species") # Name is the label for the textbox and New Species is the placeholder text inside of the textbox
    with col_color:
        new_color = st.color_picker("Color", "#56B4E9")   
    new_ratio = st.number_input("Ratio", value=1.000, format="%.3f")
    
    submitted = st.form_submit_button("Add Species")
    if submitted:
        # Add all of these inputs to the list of species
        st.session_state.species_list.append({
            'name': new_name, 
            'color': new_color, 
            'ratio': new_ratio, 
            'include': True
        })
        st.rerun() # Force a refresh to show the new list

# Display the species list including name, ratio, color and a button if the species is supposed to be included in the results
st.sidebar.markdown("**Active Species:**")
for i, species in enumerate(st.session_state.species_list):
    cols = st.sidebar.columns([1, 3, 2, 2, 1], vertical_alignment="center")
    species['color'] = cols[0].color_picker(f"cp_{i}", species['color'], label_visibility="collapsed")
    species['name'] = cols[1].text_input(f"name_{i}", species['name'], label_visibility="collapsed")
    species['ratio'] = cols[2].number_input(f"ratio_{i}", value=float(species['ratio']), format="%.3f", label_visibility="collapsed")
    species['include'] = cols[3].checkbox("Plot", value=species['include'], key=f"chk_{i}")
    
    if i > 0:
        if cols[4].button("❌", key=f"del_{i}"):
            st.session_state.species_list.pop(i)
            st.rerun()

# Auto-Calculate Background Button. Sums up the ratios of all species except background
if st.sidebar.button("Auto-Calc Background Ratio"):
    sum_others = sum(sp['ratio'] for sp in st.session_state.species_list[1:])
    st.session_state.species_list[0]['ratio'] = round(1.0 - sum_others, 3)
    st.rerun()

st.sidebar.markdown("---")

st.sidebar.header("Target Correlation Coefficients")

# Create a list of current species names for the dropdowns
species_names = [sp['name'] for sp in st.session_state.species_list]

# The "Add Ion Pair" Form
with st.sidebar.form("add_q_pair_form"):
    st.write("Define Target Q-Value:")
    col_A, col_B = st.columns(2)
    with col_A:
        sp_A = st.selectbox("Species A", species_names) # Choose ion A for the target Q
    with col_B:
        sp_B = st.selectbox("Species B", species_names) # Choose ion B for the target Q
        
    q_target_val = st.number_input("Target Q", value=1.00, step=0.01)
    
    if st.form_submit_button("Add Pair"):
        st.session_state.target_qs.append({
            'sp1_name': sp_A,
            'sp2_name': sp_B,
            'target': q_target_val
        })
        st.rerun()

# Display the Active Target Qs with Delete Buttons
st.sidebar.markdown("**Active Q values:**")
for i, pair in enumerate(st.session_state.target_qs):
    cols = st.sidebar.columns([5, 2, 1]) # 3 column setup for the name of the ions, the Q value and a delete button
    cols[0].markdown(f"<div style='margin-top: 5px;'>{pair['sp1_name']} | {pair['sp2_name']}</div>", unsafe_allow_html=True)
    cols[1].markdown(f"<div style='margin-top: 5px;'>Q: {pair['target']}</div>", unsafe_allow_html=True)
    if cols[2].button("❌", key=f"del_q_{i}"):
        st.session_state.target_qs.pop(i)
        st.rerun()

# Display the parameters of the simulation
st.sidebar.header("Parameters")
n_val = st.sidebar.number_input("Grid Size", value=1000, step=10)
dot_size_calc = 640000 / (n_val**2) # Calculates dot size to keep ratio despite changes in N
dot_size_val = st.sidebar.number_input("Dot Size", value=dot_size_calc, step=0.1)
radius_val = st.sidebar.number_input("Probe Radius", value=2.5, step=0.1)
iterations_val = st.sidebar.number_input("Markov Chain Steps", value=50000000, step=100000)
t_scaler = (200.0 / n_val)**2
init_temp_calc = 1e-6 * t_scaler
final_temp_calc = 1e-12 * t_scaler
initial_temp_val = st.sidebar.number_input("Initial Temperature", value=init_temp_calc, format="%.2e", step=1e-6)
final_temp_val = st.sidebar.number_input("Final Temperature", value=final_temp_calc, format="%.2e", step=1e-12)

# Create two columns to hold the output plots side-by-side
col1, col2 = st.columns(2)

def convert_fig_to_bytes(fig, fmt=plot_format, resolution=300):
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=resolution, bbox_inches="tight") 
    buf.seek(0)
    return buf

# Execution of the simulation
if st.sidebar.button("Run Simulation", type="primary"):
    with st.spinner("Running MCARS Engine..."):
        
        # Extract variables for the in species...
        engine_colors = [sp['color'] for sp in st.session_state.species_list]
        engine_names = [sp['name'] for sp in st.session_state.species_list] 
        engine_ratios = [sp['ratio'] for sp in st.session_state.species_list]
        engine_flags = [sp['include'] for sp in st.session_state.species_list]

        # ... and ion pairs
        engine_targets = {}
        for pair in st.session_state.target_qs:
            engine_targets[(pair['sp1_name'], pair['sp2_name'])] = pair['target']
        
        # Run Math
        start_time = time.perf_counter() # Starting a timer
        raw_data = run_mcars_math(
            n=int(n_val), name_list=engine_names, 
            use_background=True, ratios=engine_ratios, radius=radius_val,
            target_Qs=engine_targets, iterations=int(iterations_val),
            initial_temp=initial_temp_val, final_temp=final_temp_val
        )
        
        end_time = time.perf_counter() # Stop the timer
        st.session_state.compute_time = end_time - start_time # Save time
        
        st.session_state.raw_data = raw_data
        st.session_state.sim_stats = raw_data[2]
        st.session_state.swap_stats = raw_data[11]
        st.session_state.engine_targets = engine_targets

# Update colors only
if 'raw_data' in st.session_state:
    with st.spinner("Generating High-Res Figures..."):
        
        # Grab the newest colors from the sidebar
        engine_colors = [sp['color'] for sp in st.session_state.species_list]
        engine_names = [sp['name'] for sp in st.session_state.species_list]
        engine_flags = [sp['include'] for sp in st.session_state.species_list]
        
        # Run Art
        fig_surface, fig_prob, fig_yield, heatmap_figs, local_qs, fig_q_dist, fig_history = generate_mcars_plots(
            raw_data=st.session_state.raw_data,n=int(n_val), dot_size=dot_size_val, color_list=engine_colors, name_list=engine_names,
            use_background=True, plot_flags=engine_flags,target_Qs=st.session_state.engine_targets
        )
        
        st.session_state.sim_results = {
            'fig_surface': fig_surface,
            'fig_prob': fig_prob,
            'fig_yield': fig_yield,
            'fig_q_dist': fig_q_dist, 
            'fig_history': fig_history,
            'heatmap_figs': heatmap_figs,
            'stats': st.session_state.sim_stats
        }

## Dashboard right side
# Display the dashboard
if st.session_state.sim_results is not None:
    res = st.session_state.sim_results # Quick reference variable
    
    st.success("Simulation Complete!")

    # Output the simulation parameters
    sim_params = {
        "grid_size_n": int(n_val),
        "dot_size": dot_size_val,
        "radius": radius_val,
        "iterations": int(iterations_val),
        "initial_temp": initial_temp_val,
        "final_temp": final_temp_val,
        "species": st.session_state.species_list,
        "targets": st.session_state.target_qs
    }
    
    # Print statitics
    time_str = f"{st.session_state.compute_time:.2f}s" if 'compute_time' in st.session_state else ""
    st.markdown(f"### Final Simulation Statistics - {time_str}")
    for pair in res['stats']:
        st.markdown(f"**Target Pair: {pair['spA']} | {pair['spB']}**")
        metric_cols = st.columns(4)
        metric_cols[0].metric(label=f"Yield ({pair['spA']})", value=f"{pair['yA']:.3f}")
        metric_cols[1].metric(label=f"Cond Yield ({pair['spA']} | {pair['spB']})", value=f"{pair['yA_in_B']:.3f}")
        metric_cols[2].metric(label="Target Q", value=f"{pair['target_q']:.3f}")
    q_diff = pair['achieved_q'] - pair['target_q'] # Show 
    metric_cols[3].metric(label="Achieved Q", value=f"{pair['achieved_q']:.3f}", delta=f"{q_diff:.3f}", delta_color="inverse") # Show achieved Q, with a green/red delta showing how close it got to the target

    st.markdown("### Thermodynamics & Swap Statistics")
    swap_cols = st.columns(4)
    # Using :, formats the numbers with commas so millions are readable
    swap_cols[0].metric("Accepted (Lower Loss)", f"{st.session_state.swap_stats['accepted_good']:,}")
    swap_cols[1].metric("Accepted (Thermal Jump)", f"{st.session_state.swap_stats['accepted_bad']:,}")
    swap_cols[2].metric("Rejected (Higher Loss)", f"{st.session_state.swap_stats['rejected']:,}")
    swap_cols[3].metric("Skipped (Identical Ions)", f"{st.session_state.swap_stats['skipped']:,}")
    
    st.markdown("---")

    # render individual plots
    st.subheader("Simulated Surface Map")
    quick_buf_surf = io.BytesIO()
    res['fig_surface'].savefig(quick_buf_surf, format="png", dpi=80, bbox_inches="tight")
    st.image(quick_buf_surf, use_container_width=True)
    plt.close(res['fig_surface']) # Destroy the image after showing it to save RAM

    st.markdown("---")
    
    # Build a list of the figures the user actually asked to see based on the checkboxes
    figures_to_display = []
    figures_to_display.append(("Probability Distributions", res['fig_prob']))
    figures_to_display.append(("Yield Comparisons", res['fig_yield']))
    figures_to_display.append(("Q Distributions", res['fig_q_dist']))
    figures_to_display.append(("History", res['fig_history']))
    for i, hm in enumerate(res['heatmap_figs']):
        figures_to_display.append((f"Local Q-Value Heatmap {i+1}", hm))
            
    # Draw them in a 2-column grid with Download Buttons
    if plot_format == "pdf":
        correct_mime = "application/pdf"
    else:
        correct_mime = "image/png"

    
    for i in range(0, len(figures_to_display), 2):
        c1, c2 = st.columns(2)
        
        with c1:
            title, fig = figures_to_display[i]
            st.subheader(title)
            quick_buf = io.BytesIO()
            fig.savefig(quick_buf, format="png", dpi=80, bbox_inches="tight")
            plt.close(fig)
            st.image(quick_buf)
            img_bytes = convert_fig_to_bytes(fig)
            st.download_button(label=f"⬇️ Download", data=img_bytes, file_name=f"{title.replace(' ', '_')}.{plot_format}", mime=correct_mime, key=f"dl_{i}")
            
        if i + 1 < len(figures_to_display):
            with c2:
                title, fig = figures_to_display[i + 1]
                st.subheader(title)
                quick_buf = io.BytesIO()
                fig.savefig(quick_buf, format="png", dpi=80, bbox_inches="tight")
                plt.close(fig)
                st.image(quick_buf)
                img_bytes = convert_fig_to_bytes(fig)
                st.download_button(label=f"⬇️ Download", data=img_bytes, file_name=f"{title.replace(' ', '_')}.{plot_format}", mime=correct_mime, key=f"dl_{i+1}")

    # Compile and download raw data

    # Convert dictionary to a printed JSON string
    param_json = json.dumps(sim_params, indent=4)
    
    st.download_button(
        label="📄 Download Simulation Parameters (.json)",
        data=param_json,
        file_name="mcars_parameters.json",
        mime="application/json"
    )
    
    try:
        # 1. Unpack all data from the session state payload
        spot_counts, final_qs, sim_stats, coords, colors_int, spot_centers, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_stats = st.session_state.raw_data
        engine_names = [sp['name'] for sp in st.session_state.species_list]
        engine_flags = [sp['include'] for sp in st.session_state.species_list]
        total_probes = spot_counts.shape[0]
        
        # 2. Re-calculate local curves for Probability Distributions
        prob_data = {}
        for idx, name in enumerate(engine_names):
            if engine_flags[idx]:
                u, f = np.unique(spot_counts[:, idx], return_counts=True)
                freq_map = dict(zip(u, f / total_probes))
                prob_data[f"P(N)_{name}"] = freq_map
        
        # Format the probability distribution mapping into a uniform dataframe
        all_counts = sorted(list(set([k for name in engine_names for k in np.unique(spot_counts[:, engine_names.index(name)])])))
        df_prob = pd.DataFrame({"N": all_counts})
        for col_name, freq_map in prob_data.items():
            df_prob[col_name] = df_prob["N"].map(freq_map).fillna(0.0)

        # 3. Assemble Yield Bar Chart Data
        yield_labels = []
        yield_values = []
        
        # Global Independent Yields
        for idx, name in enumerate(engine_names):
            if engine_flags[idx]:
                yield_labels.append(f"Independent_{name}")
                yield_values.append(np.mean(spot_counts[:, idx]))
                
        # Conditional Dependent Yields
        for (nA, nB) in st.session_state.engine_targets.keys():
            iA = engine_names.index(nA)
            iB = engine_names.index(nB)
            if engine_flags[iA]:
                mask_B = spot_counts[:, iB] > 0
                yA_in_B = np.mean(spot_counts[mask_B, iA]) if np.sum(mask_B) > 0 else 0.0
                yield_labels.append(f"Dependent_{nA}_given_{nB}")
                yield_values.append(yA_in_B)
                
        df_yield = pd.DataFrame({"Metric": yield_labels, "Value": yield_values})

        # Generate the 10k Annealing Step History Log
        df_history = pd.DataFrame({
            "Step": h_steps,
            "Loss": h_losses,
            "Temperature": h_temps,
            "Interval_Accepted_Good": h_swaps[:, 0],
            "Interval_Accepted_Bad": h_swaps[:, 1],
            "Interval_Rejected": h_swaps[:, 2],
            "Interval_Skipped": h_swaps[:, 3]
        })
        
        # Dynamic tracking columns for each target pair's path
        for idx, (nA, nB) in enumerate(st.session_state.engine_targets.keys()):
            df_history[f"Q({nA}|{nB})"] = h_qs[:, idx]

        df_q_hist = pd.DataFrame()
        for (nA, nB) in st.session_state.engine_targets.keys():
            iA = engine_names.index(nA)
            iB = engine_names.index(nB)
            if engine_flags[iA] and engine_flags[iB]:
                q_vals, _ = local_qs[(nA, nB)]
                if len(q_vals) > 0:
                    min_q = math.floor(np.min(q_vals) * 20) / 20
                    max_q = math.ceil(np.max(q_vals) * 20) / 20
                    bins = np.arange(min_q, max_q + 0.05, 0.05)
                    
                    # Compute counts and bin edges
                    counts, edges = np.histogram(q_vals, bins=bins)
                    probabilities = counts / len(q_vals)
                    
                    # Create labels for the 0.05 intervals
                    bin_labels = [f"{edges[j]:.2f} - {edges[j+1]:.2f}" for j in range(len(counts))]
                    
                    # Add to our export data frame
                    temp_df = pd.DataFrame({
                        f"Bin_Range_{nA}|{nB}": bin_labels,
                        f"Probability_{nA}|{nB}": probabilities
                    })
                    df_q_hist = pd.concat([df_q_hist, temp_df], axis=1)
    
        if st.checkbox("⚙️ Compile High-Resolution Master Export"): # Only run the heavy math if the user checks this box
            with st.spinner("Rendering 400 DPI surface map and vector graphics..."): # Loading animation
        
                # Create the ZIP buffer
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, "w") as zip_file:
                    
                    # Add Dataframes (CSVs)
                    zip_file.writestr("data_history.csv", df_history.to_csv(index=False))
                    zip_file.writestr("data_probability_distributions.csv", df_prob.to_csv(index=False))
                    zip_file.writestr("data_yields.csv", df_yield.to_csv(index=False))
                    zip_file.writestr("data_local_q_distributions.csv", df_q_hist.to_csv(index=False))
                    
                    # Add Simulation Parameters (JSON)
                    zip_file.writestr("mcars_parameters.json", param_json)
                    
                    # Add High-Res Figures
                    zip_file.writestr(
                        "plot_01_surface_map.png", 
                        convert_fig_to_bytes(res['fig_surface'], fmt="png", resolution=400).getvalue()) # Surface map is always at 400 dpi
                    
                    # The plots use the users selected format with a resolution of 250 dpi
                    zip_file.writestr(
                        f"plot_02_probability_distributions.{plot_format}", 
                        convert_fig_to_bytes(res['fig_prob'], fmt=plot_format, resolution=250).getvalue())
                    zip_file.writestr(
                        f"plot_03_yields.{plot_format}", 
                        convert_fig_to_bytes(res['fig_yield'], fmt=plot_format, resolution=250).getvalue())
                    zip_file.writestr(
                        f"plot_04_q_distributions.{plot_format}", 
                        convert_fig_to_bytes(res['fig_q_dist'], fmt=plot_format, resolution=250).getvalue())
                    zip_file.writestr(
                        f"plot_05_history.{plot_format}", 
                        convert_fig_to_bytes(res['fig_history'], fmt=plot_format, resolution=250).getvalue())
                    
                    # Heatmaps are always png because they are quite a lot of datapoints
                    for i, hm in enumerate(res['heatmap_figs']):
                        zip_file.writestr(
                            f"plot_06_heatmap_{i+1}.png", 
                            convert_fig_to_bytes(hm, fmt="png", resolution=300).getvalue()
                        )
                
            # 4. Reveal the download button ONLY when the rendering is finished
            st.success("Rendering complete!")
            st.download_button(
                label="⬇️ Download Master ZIP",
                data=zip_buffer.getvalue(),
                file_name="MCARS_Master_Export.zip",
                mime="application/zip"
            )
        
    except Exception as e:
        st.error(f"Error compiling export package: {e}")

else:
    st.info("👈 Adjust parameters in the sidebar and click 'Run Simulation' to begin.")