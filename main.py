import io
import os
import json
import math
import time
import socket
import zipfile
import base64
import argparse
import numpy as np
import pandas as pd
from nicegui import ui, run
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from MCARS_base import run_mcars_math, generate_mcars_plots, estimate_temperature_range
from MCARS_advanced import NUM_N_BINS, MAX_N
import mcars_api  # noqa: F401  Adds the /api job routes (used by SAMPI and other programs) to this server

version_number = '3.2'

COLORMAP_OPTIONS = [
    "inferno", "viridis", "magma", "plasma", "turbo",   # sequential
    "RdBu_r", "coolwarm", "seismic", "bwr",             # diverging
]
DIVERGING_COLORMAPS = {"RdBu_r", "coolwarm", "seismic", "bwr"}

SURFACE_COLOR = '#000000'       # Background color of the boxes
PRIMARY_COLOR = '#1297cc'       #Blue-ish color for highlights

RADIUS_BUTTONS = '15px'         # Different radii for different types of boxes
RADIUS_BOXES = '20px'
RADIUS_INPUTS = '12px'
ROW_HEIGHT = 40                 # Height of boxes in px
INPUT_PROPS = 'outlined dense'  # Gives a visual outline for boxes
CARD_PROPS = 'bordered'         # Gives a border to cards
CARD_STYLE = f'border-radius: {RADIUS_BOXES};'

HIDE_NUMBER_SPINNER_CSS = '''
input[type=number]::-webkit-inner-spin-button,
input[type=number]::-webkit-outer-spin-button {-webkit-appearance: none;margin: 0;}
input[type=number] {-moz-appearance: textfield;}
'''

FORCE_SURFACE_CSS = f'''html, body, #q-app, .q-layout, .q-page, .q-page-container {{background-color: {SURFACE_COLOR} !important;}}'''

def styled(element):
    return element.props(INPUT_PROPS).classes('mcars-input').style(f'height: {ROW_HEIGHT}px;')

# Used to display a low res preview of the graphs before rendering high-res figures
def convert_fig_to_bytes(fig, fmt="png", resolution=300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=resolution, bbox_inches="tight")
    buf.seek(0)
    return buf.read()

def fig_to_data_url(fig, resolution=90) -> str:
    png_bytes = convert_fig_to_bytes(fig, fmt="png", resolution=resolution)
    encoded = base64.b64encode(png_bytes).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

def _build_qdist_plotly_figure(local_qs, local_qs_advanced, color_list, name_list):
    n2i = {name: i for i, name in enumerate(name_list)}
    fig = go.Figure()

    def add_trace(q_vals, label, color, dashed):
        if len(q_vals) == 0:
            return
        min_q = math.floor(np.min(q_vals) * 20) / 20
        max_val = min(50.0, np.max(q_vals))
        max_q = math.ceil(max_val * 20) / 20
        bins = np.arange(min_q, max_q + 0.05, 0.05)
        counts, edges = np.histogram(q_vals, bins=bins)
        probabilities = counts / len(q_vals)
        fig.add_trace(go.Scatter(
            x=edges[:-1], y=probabilities, mode='lines', name=label,
            line=dict(shape='hv', color=color),))

    for (nA, nB), (q_vals, mask_B) in local_qs.items():
        add_trace(q_vals, f"Q({nA}|{nB})", color_list[n2i[nA]], dashed=False)

    for (nA, nB, n_val), (q_vals, mask_N) in local_qs_advanced.items():
        add_trace(q_vals, f"Q({nA}|{nB}, N={n_val})", color_list[n2i[nA]], dashed=True)

    fig.update_layout(
        xaxis_title='Local Q Value', yaxis_title='Probability',
        margin=dict(l=40, r=20, t=20, b=40), template='plotly_dark',)
    return fig

def make_color_patch(initial_color: str, on_pick=None):
    patch = ui.button(color=None).classes('border').style(
        f'background-color: {initial_color} !important; min-width: 0; padding: 0; '
        f'height: {ROW_HEIGHT}px; width: {ROW_HEIGHT}px; border-radius: {RADIUS_BOXES};')

    def handle_pick(e):
        patch.style(
            f'background-color: {e.color} !important; min-width: 0; padding: 0; '
            f'height: {ROW_HEIGHT}px; width: {ROW_HEIGHT}px; border-radius: {RADIUS_BOXES};')
        if on_pick:
            on_pick(e.color)

    # Color picker for the species manager
    with patch:
        ui.color_picker(on_pick=handle_pick)

    return patch

# =========================
# Design of the page itself
# =========================

@ui.page('/')
def main_page():
    ui.colors(primary=PRIMARY_COLOR, dark=SURFACE_COLOR)
    ui.query('body').style(f'background-color: {SURFACE_COLOR} !important;')
    
    # See HIDE_NUMBER_SPINNER_CSS above for why this matters for alignment.
    ui.add_head_html(f'<style>{HIDE_NUMBER_SPINNER_CSS}</style>')

    species_list = [
        {'name': 'Background', 'color': '#D3D3D3', 'ratio': 1.0},
    ]
    target_qs = []  # Input for ion pairs and their Q value
    distribution_targets_list = []  # Takes P(N) entries
    last_run = {} # Holds all the data from a finished simulation

    # Enable dark mode
    dark_mode = ui.dark_mode(value=True)

    # Header
    with ui.header().classes('items-center justify-between px-4'):
        with ui.row().classes('items-center gap-3'):
            ui.icon('hub').classes('text-2xl')
            with ui.column().classes('gap-0'):
                ui.label(f'MCARS {version_number}').classes('text-xl font-bold leading-none')
                ui.label('Monte Carlo Annealing for the Reconstruction of Surfaces').classes('text-xs opacity-70 leading-none')
        ui.switch('Dark mode').bind_value(dark_mode).props('color=white keep-color')

    # Resizable dashboard
    splitter = ui.splitter(value=32).classes('w-full h-full')

    with splitter.before:
        with ui.column().classes('w-full gap-6 p-4'):

            # Load a parameter file
            async def handle_config_upload(e):
                try:
                    params = json.loads(await e.file.text())
            
                    species_list.clear()
                    for sp in params.get('species', []):
                        species_list.append({
                            'name': sp.get('name', 'Unnamed'),
                            'color': sp.get('color', '#56B4E9'),
                            'ratio': sp.get('ratio', 1.0),})
                    if not species_list:
                        species_list.append({'name': 'Background', 'color': '#D3D3D3', 'ratio': 1.0})
            
                    target_qs.clear()
                    for t in params.get('targets', []):
                        sp1 = t.get('sp1_name', t.get('sp1'))
                        sp2 = t.get('sp2_name', t.get('sp2'))
                        if t.get('advanced'):
                            per_n = {int(n_str): target_q for n_str, target_q in t.get('per_n', {}).items()}
                            target_qs.append({'sp1_name': sp1, 'sp2_name': sp2, 'advanced': True, 'per_n': per_n})
                        else:
                            target_qs.append({'sp1_name': sp1, 'sp2_name': sp2, 'advanced': False, 'target': t.get('target', 1.0)})

                    distribution_targets_list.clear()
                    for d in params.get('distribution_targets', []):
                        per_n = {int(n_str): target_p for n_str, target_p in d.get('per_n', {}).items()}
                        distribution_targets_list.append({'species_name': d['species_name'], 'per_n': per_n})
                    
                    if 'grid_size_n' in params:
                        n_input.set_value(params['grid_size_n'])
                    if 'dot_size' in params:
                        dot_input.set_value(params['dot_size'])
                    if 'radius' in params:
                        radius_input.set_value(params['radius'])
                    if 'iterations' in params:
                        iter_input.set_value(params['iterations'])
                    if 'initial_temp' in params:
                        init_temp_input.set_value(params['initial_temp'])
                    if 'final_temp' in params:
                        final_temp_input.set_value(params['final_temp'])
                    seed_input.set_value(params.get('seed'))  # Blank (None) means a new random seed for every run
            
                    render_species()
                    render_pairs()
                    render_distributions()
                    ui.notify(f'Loaded {e.file.name}', type='positive')
            
                except Exception as ex:
                    ui.notify(f'Could not load that file: {ex}', type='negative')

            with ui.card().classes('w-full p-4').props(CARD_PROPS).style(CARD_STYLE):
                ui.label('Load Configuration').classes('text-lg font-semibold mb-2')
                ui.upload(label='Upload mcars_parameters.json', on_upload=handle_config_upload, max_files=1, auto_upload=True,).props('accept=.json').classes('w-full').classes('w-full mcars-uploader')
                ui.add_head_html('<style>.mcars-uploader .q-uploader__subtitle { display: none; }</style>')

            # Export & Display
            with ui.card().classes('w-full p-4').props(CARD_PROPS).style(CARD_STYLE):
                ui.label('Export & Display').classes('text-lg font-semibold mb-2')
                pdf_switch = ui.switch('Export plots as PDF instead of PNG', value=True)
                ui.label('Heatmap Colormap').classes('text-sm mt-3')
                cmap_select = styled(ui.select(COLORMAP_OPTIONS, value='inferno')).classes('w-full cmap-select-radius')
                ui.add_head_html(f'<style>.mcars-input .q-field__control {{ border-radius: {RADIUS_INPUTS} !important; }}</style>')

            # ===============
            # SPECIES MANAGER
            # ===============
            with ui.column().classes('w-full gap-3'):
                ui.label('Species Manager').classes('text-lg font-semibold')

                # Add-new-species
                with ui.card().classes('w-full p-4 gap-3').props(CARD_PROPS).style(CARD_STYLE):
                    with ui.row().classes('w-full gap-4 items-start no-wrap'):
                        with ui.column().classes('flex-grow gap-1'):
                            ui.label('Name').classes('text-sm')
                            new_species_name = styled(ui.input(placeholder='New Species')).classes('w-full')
                        with ui.column().classes('gap-1 items-center'):
                            ui.label('Color').classes('text-sm')
                            new_species_color = {'hex': '#56B4E9'}
                            new_species_patch = make_color_patch(new_species_color['hex'], on_pick=lambda hex_color: new_species_color.__setitem__('hex', hex_color),)

                    with ui.column().classes('w-full gap-1'):
                        ui.label('Ratio').classes('text-sm')
                        new_species_ratio = styled(ui.number(value=1.0, format='%.3f', step=0.1)).classes('w-full')

                    def add_species():
                        if new_species_name.value:
                            species_list.append({'name': new_species_name.value, 'color': new_species_color['hex'], 'ratio': new_species_ratio.value,})
                            new_species_name.value = ''
                            new_species_color['hex'] = '#56B4E9'
                            new_species_patch.style(f'background-color: #56B4E9 !important; min-width: 0; padding: 0; 'f'height: {ROW_HEIGHT}px; width: {ROW_HEIGHT}px; border-radius: {RADIUS_BOXES};')
                            new_species_ratio.set_value(1.0)
                            render_species()

                    ui.button('Add Species', on_click=add_species, color=None).props('outline').style(f'border-radius: {RADIUS_BUTTONS};')

                # Active species list
                ui.label('Active Species:').classes('text-md font-semibold mt-1')
                species_container = ui.column().classes('w-full gap-3')

                def refresh_species_selects():
                    current_names = [sp['name'] for sp in species_list]
                    sp_a_select.options = current_names
                    sp_b_select.options = current_names
                    dist_species_select.options = current_names
                    if sp_a_select.value not in current_names:
                        sp_a_select.value = current_names[0] if current_names else None
                    if sp_b_select.value not in current_names:
                        sp_b_select.value = current_names[0] if current_names else None
                    if dist_species_select.value not in current_names:
                        dist_species_select.value = current_names[0] if current_names else None
                    sp_a_select.update()
                    sp_b_select.update()
                    dist_species_select.update()

                def render_species():
                    species_container.clear()
                    with species_container:
                        for i, sp in enumerate(species_list):
                            with ui.row().classes('items-center gap-3 w-full'):
                                make_color_patch(sp['color'], on_pick=lambda hex_color, sp=sp: sp.__setitem__('color', hex_color),)
                                styled(ui.input(value=sp['name'], on_change=lambda e, sp=sp: (sp.__setitem__('name', e.value), refresh_species_selects()),)).classes('flex-grow')
                                styled(ui.number(value=sp['ratio'], format='%.3f', on_change=lambda e, sp=sp: sp.__setitem__('ratio', e.value),)).classes('w-28')
                                if i > 0:  # Delete button
                                    ui.button(icon='close', on_click=lambda _, 
                                    i=i: remove_species(i)).props('outline dense color=negative').style(f'height: {ROW_HEIGHT}px; width: {ROW_HEIGHT}px; border-radius: {RADIUS_BOXES};' 
                                    f'display: flex; align-items: center; justify-content: center; padding: 0;')
                                else:      # Invisible button for background
                                    ui.element('div').style(f'width: {ROW_HEIGHT}px; height: {ROW_HEIGHT}px;')
                    refresh_species_selects()

                def remove_species(i):
                    species_list.pop(i)
                    render_species()

                def auto_calc_background():
                    if len(species_list) < 2:
                        ui.notify('Add at least one non-background species first.', type='warning')
                        return
                    sum_others = sum(sp['ratio'] for sp in species_list[1:])
                    species_list[0]['ratio'] = round(1.0 - sum_others, 3)
                    render_species()

                ui.button('Auto-Calc Background Ratio', on_click=auto_calc_background, color=None).classes('w-full').props('outline').style(f'border-radius: {RADIUS_BUTTONS};')

            # ================================
            # TARGET PROBABILITY DISTRIBUTIONS
            # ================================
            with ui.column().classes('w-full gap-3'):
                ui.label('Target Probability Distributions').classes('text-lg font-semibold')

                # ---- Add-new-distribution card ----
                with ui.card().classes('w-full p-4 gap-3').props(CARD_PROPS).style(CARD_STYLE):
                    ui.label('Species').classes('text-sm')
                    initial_dist_names = [sp['name'] for sp in species_list]
                    dist_species_select = styled(ui.select(initial_dist_names, value=initial_dist_names[0])).classes('w-full')

                    pending_dist_per_n = {}  # {N: target_p} for the distribution currently being built

                    ui.label(f'Target P(N) (N = 0 to {MAX_N})').classes('text-sm mt-2')
                    with ui.row().classes('w-full gap-2 items-end no-wrap'):
                        dist_n_value_input = styled(ui.number(label='N', value=0, step=1, min=0, max=MAX_N)).classes('w-24')
                        dist_n_target_input = styled(ui.number(label='Target P(N)', value=0.1, step=0.001, format='%.4f')).classes('flex-grow')

                        def add_pending_dist_n():
                            n_val = int(dist_n_value_input.value)
                            if n_val < 0 or n_val > MAX_N:
                                ui.notify(f'N must be between 0 and {MAX_N}.', type='warning')
                                return
                            pending_dist_per_n[n_val] = dist_n_target_input.value
                            render_pending_dist_per_n()

                        ui.button(icon='add', on_click=add_pending_dist_n, color=None).props('dense')

                    pending_dist_list_container = ui.column().classes('w-full gap-1')

                    def render_pending_dist_per_n():
                        pending_dist_list_container.clear()
                        with pending_dist_list_container:
                            for n_val, target_p in sorted(pending_dist_per_n.items()):
                                with ui.row().classes('items-center justify-between gap-2 w-full'):
                                    ui.label(f"N={n_val}: P={target_p:.4f}").classes('text-sm')
                                    ui.button(icon='close', on_click=lambda _, n=n_val: remove_pending_dist_n(n)).props('flat dense round color=negative')

                    def remove_pending_dist_n(n_val):
                        pending_dist_per_n.pop(n_val, None)
                        render_pending_dist_per_n()

                    def add_distribution():
                        if not pending_dist_per_n:
                            ui.notify('Add at least one N value first.', type='warning')
                            return
                        distribution_targets_list.append({
                            'species_name': dist_species_select.value,
                            'per_n': dict(pending_dist_per_n),
                        })
                        pending_dist_per_n.clear()
                        render_pending_dist_per_n()
                        render_distributions()

                    ui.button('Add Distribution', on_click=add_distribution, color=None).props('outline').style(f'border-radius: {RADIUS_BUTTONS};').classes('mt-2')

                # Active distributions list
                ui.label('Active Distributions:').classes('text-md font-semibold mt-1')
                distributions_container = ui.column().classes('w-full gap-3')

                def render_distributions():
                    distributions_container.clear()
                    with distributions_container:
                        for i, dist in enumerate(distribution_targets_list):
                            with ui.row().classes('items-center gap-3 w-full'):
                                ui.label(dist['species_name']).classes('w-64')
                                n_summary = ', '.join(f"N={n}:{p:.4f}" for n, p in sorted(dist['per_n'].items()))
                                ui.label(n_summary).classes('opacity-70 flex-grow')
                                ui.button(icon='close', on_click=lambda _, i=i: remove_distribution(i)).props('outline dense color=negative').style(
                                    f'height: {ROW_HEIGHT}px; width: {ROW_HEIGHT}px; border-radius: {RADIUS_BOXES};'
                                )

                def remove_distribution(i):
                    distribution_targets_list.pop(i)
                    render_distributions()

            # ===============================
            # TARGET CORRELATION COEFFICIENTS
            # ===============================
            with ui.column().classes('w-full gap-3'):
                ui.label('Target Correlation Coefficients').classes('text-lg font-semibold')

                # ---- Add-new-pair card ----
                with ui.card().classes('w-full p-4 gap-3').props(CARD_PROPS).style(CARD_STYLE):
                    with ui.row().classes('w-full gap-4 no-wrap'):
                        with ui.column().classes('flex-grow gap-1'):
                            ui.label('Species A').classes('text-sm')
                            initial_names = [sp['name'] for sp in species_list]
                            sp_a_select = styled(ui.select(initial_names, value=initial_names[0])).classes('w-full')
                        with ui.column().classes('flex-grow gap-1'):
                            ui.label('Species B').classes('text-sm')
                            sp_b_select = styled(ui.select(initial_names, value=initial_names[0])).classes('w-full')
                            
                    pending_per_n = {}  # {N: target_q} for the pair currently being built, before "Add Pair" is clicked
                    use_advanced_checkbox = ui.checkbox('Use Advanced (target Q at specific N values)')

                    # Standard target input — visible only when Advanced is OFF
                    with ui.column().classes('w-full gap-1') as standard_target_column:
                        ui.label('Target Q').classes('text-sm')
                        q_target_input = styled(ui.number(value=1.0, step=0.01)).classes('w-full')
                    standard_target_column.bind_visibility_from(use_advanced_checkbox, 'value', backward=lambda v: not v)

                    # Advanced per-N sub-form — visible only when Advanced is ON.
                    with ui.column().classes('w-full gap-2') as advanced_column:
                        ui.label(f'Per-N Targets (N = 0 to {MAX_N})').classes('text-sm')
                        with ui.row().classes('w-full gap-2 items-end no-wrap'):
                            n_value_input = styled(ui.number(label='N', value=0, step=1, min=0, max=MAX_N)).classes('w-24')
                            n_target_input = styled(ui.number(label='Target Q at this N', value=1.0, step=0.01)).classes('flex-grow')

                            def add_pending_n():
                                n_val = int(n_value_input.value)
                                if n_val < 0 or n_val > MAX_N:
                                    ui.notify(f'N must be between 0 and {MAX_N}.', type='warning')
                                    return
                                pending_per_n[n_val] = n_target_input.value
                                render_pending_per_n()

                            ui.button(icon='add', on_click=add_pending_n, color=None).props('dense')

                        per_n_list_container = ui.column().classes('w-full gap-1')

                        def render_pending_per_n():
                            per_n_list_container.clear()
                            with per_n_list_container:
                                for n_val, target_q in sorted(pending_per_n.items()):
                                    with ui.row().classes('items-center justify-between gap-2 w-full'):
                                        ui.label(f"N={n_val}: Q={target_q:.3f}").classes('text-sm')
                                        ui.button(icon='close', on_click=lambda _, n=n_val: remove_pending_n(n)).props('flat dense round color=negative')

                        def remove_pending_n(n_val):
                            pending_per_n.pop(n_val, None)
                            render_pending_per_n()

                    advanced_column.bind_visibility_from(use_advanced_checkbox, 'value')

                    def add_pair():
                        if use_advanced_checkbox.value:
                            if not pending_per_n:
                                ui.notify('Add at least one N value first.', type='warning')
                                return
                            target_qs.append({
                                'sp1_name': sp_a_select.value, 'sp2_name': sp_b_select.value,
                                'advanced': True, 'per_n': dict(pending_per_n),
                            })
                            pending_per_n.clear()
                            render_pending_per_n()
                        else:
                            target_qs.append({
                                'sp1_name': sp_a_select.value, 'sp2_name': sp_b_select.value,
                                'advanced': False, 'target': q_target_input.value,
                            })
                        render_pairs()

                    ui.button('Add Pair', on_click=add_pair, color=None).props('outline').style(f'border-radius: {RADIUS_BUTTONS};')

                # Active pairs list
                ui.label('Active Q values:').classes('text-md font-semibold mt-1')
                pairs_container = ui.column().classes('w-full gap-3')

                def render_pairs():
                    pairs_container.clear()
                    with pairs_container:
                        for i, pair in enumerate(target_qs):
                            with ui.row().classes('items-center gap-3 w-full'):
                                ui.label(f"{pair['sp1_name']} | {pair['sp2_name']}").classes('w-64')
                                if pair.get('advanced'):
                                    n_summary = ', '.join(f"N={n}:{t:.2f}" for n, t in sorted(pair['per_n'].items()))
                                    ui.label(f"Advanced — {n_summary}").classes('opacity-70 flex-grow')
                                else:
                                    ui.label(f"Q: {pair['target']:.1f}").classes('opacity-70 flex-grow')
                                ui.button(icon='close', on_click=lambda _, i=i: remove_pair(i)).props('outline dense color=negative').style(f'height: {ROW_HEIGHT}px; width: {ROW_HEIGHT}px; border-radius: {RADIUS_BOXES};')

                def remove_pair(i):
                    target_qs.pop(i)
                    render_pairs()
                    
                render_species()
                render_pairs()
                render_distributions()
            
            # Parameters
            with ui.card().classes('w-full p-4 gap-4').props(CARD_PROPS).style(CARD_STYLE):
                ui.label('Parameters').classes('text-lg font-semibold mb-1')

                def update_n_dependents():
                    n = n_input.value
                    if not n or n <= 0:
                        return
                    dot_input.set_value(640000 / (n ** 2))
                    t_scale = (200.0 / n) ** 2
                    init_temp_input.set_value(1e-6 * t_scale)
                    final_temp_input.set_value(1e-12 * t_scale)

                with ui.column().classes('w-full gap-1'):
                    ui.label('Grid Size').classes('text-sm')
                    n_input = styled(ui.number(value=1000, step=10, on_change=lambda e: update_n_dependents())).classes('w-full')
                with ui.column().classes('w-full gap-1'):
                    ui.label('Dot Size').classes('text-sm')
                    dot_input = styled(ui.number(value=0.64, step=0.01, format='%.3f')).classes('w-full')
                with ui.column().classes('w-full gap-1'):
                    ui.label('Probe Radius').classes('text-sm')
                    radius_input = styled(ui.number(value=2.5, step=0.1)).classes('w-full')
                with ui.column().classes('w-full gap-1'):
                    ui.label('Steps').classes('text-sm')
                    iter_input = styled(ui.number(value=50_000_000, step=1_000_000)).classes('w-full')
                with ui.column().classes('w-full gap-1'):
                    ui.label('Initial Temperature').classes('text-sm')
                    init_temp_input = styled(ui.number(value=4e-8, format='%.2e')).classes('w-full')
                with ui.column().classes('w-full gap-1'):
                    ui.label('Final Temperature').classes('text-sm')
                    final_temp_input = styled(ui.number(value=4e-14, format='%.2e')).classes('w-full')
                with ui.column().classes('w-full gap-1'):
                    ui.label('Random Seed (leave blank for a new random seed)').classes('text-sm')
                    seed_input = styled(ui.number(value=None, min=0, max=2**31 - 1, step=1, format='%d')).classes('w-full')
                async def auto_detect_temp_range():
                    if not target_qs:
                        ui.notify('Add at least one target Q pair first.', type='warning')
                        return

                    status_label.text = 'Calibrating temperature range...'

                    engine_names_cal = [sp['name'] for sp in species_list]
                    engine_ratios_cal = [sp['ratio'] for sp in species_list]
                    engine_targets_cal = {(p['sp1_name'], p['sp2_name']): p['target'] for p in target_qs if not p.get('advanced')}
                    engine_advanced_cal = {}
                    for p in target_qs:
                        if p.get('advanced'):
                            per_n_list = [None] * NUM_N_BINS
                            for n_val, target_q in p['per_n'].items():
                                per_n_list[n_val] = target_q
                            engine_advanced_cal[(p['sp1_name'], p['sp2_name'])] = per_n_list
                    engine_dist_cal = {}
                    for d in distribution_targets_list:
                        per_n_list = [None] * NUM_N_BINS
                        for n_val, target_p in d['per_n'].items():
                            per_n_list[n_val] = target_p
                        engine_dist_cal[d['species_name']] = per_n_list

                    try:
                        new_initial, new_final = await run.cpu_bound(
                            estimate_temperature_range,
                            n=int(n_input.value), name_list=engine_names_cal, ratios=engine_ratios_cal, radius=radius_input.value,
                            target_Qs=engine_targets_cal, advanced_target_Qs=engine_advanced_cal,
                            distribution_targets=engine_dist_cal,)
                        init_temp_input.set_value(new_initial)
                        final_temp_input.set_value(new_final)
                        ui.notify(f'Calibrated: initial={new_initial:.2e}, final={new_final:.2e}', type='positive')
                        status_label.text = 'Done.'
                    except Exception as e:
                        ui.notify(f'Calibration failed: {e}', type='negative')
                        status_label.text = 'Error — see notification.'

                ui.button('Auto-Detect Temperature Range', on_click=auto_detect_temp_range, color=None).classes('w-full mt-1').props('outline').style(f'border-radius: {RADIUS_BUTTONS};')
                def current_config_dict():
                    return {
                        "grid_size_n": int(n_input.value),
                        "dot_size": dot_input.value,
                        "radius": radius_input.value,
                        "iterations": int(iter_input.value),
                        "initial_temp": init_temp_input.value,
                        "final_temp": final_temp_input.value,
                        "seed": int(seed_input.value) if seed_input.value is not None else None,
                        "species": species_list,
                        "targets": target_qs,
                        "distribution_targets": distribution_targets_list,}

                def save_config():
                    data = json.dumps(current_config_dict(), indent=4).encode('utf-8')
                    ui.download(data, 'mcars_parameters.json')

                ui.button('Download Config (.json)', on_click=save_config, color=None).classes('w-full mt-1').props('outline').style(f'border-radius: {RADIUS_BUTTONS};')

            # Run Simulation
            with ui.card().classes('w-full p-4 gap-2').props(CARD_PROPS).style(CARD_STYLE):
                run_button = ui.button('Run Simulation', color='primary').props('text-color=white').classes('w-full').style(f'border-radius: {RADIUS_BUTTONS};')
                refresh_button = ui.button('Refresh Colors / Colormap', color=None).classes('w-full').props('outline').style(f'border-radius: {RADIUS_BUTTONS};')
                refresh_button.disable()  # nothing to refresh until a run has happened
                status_label = ui.label('')
                spinner = ui.spinner(size='lg')
                spinner.visible = False

    # ===================
    # MAIN AREA (results)
    # ===================
    with splitter.after:
        with ui.column().classes('w-full gap-6 p-6'):
            stats_area = ui.column().classes('w-full')
            surface_area = ui.column().classes('w-full')
            other_plots_area = ui.row().classes('w-full flex-wrap gap-4')
            export_area = ui.column().classes('w-full')

    # ================
    # RESULT RENDERING
    # ================

    # Running on a different thread to avoid timeouts
    async def render_results():
        if not last_run:
            return

        raw_data = last_run['raw_data']
        engine_names = last_run['engine_names']
        engine_targets = last_run['engine_targets']
        swap_stats = last_run['swap_stats']

        name_to_color = {sp['name']: sp['color'] for sp in species_list}
        current_colors = [name_to_color.get(name, last_run['engine_colors_snapshot'][i]) for i, name in enumerate(engine_names)]

        # run.io_bound runs generate_mcars_plots in different threads for better performance
        fig_surface, fig_prob, fig_loss, heatmap_figs, local_qs, fig_q_dist, fig_history, local_qs_advanced, fig_adv_history = await run.io_bound(
            generate_mcars_plots,
            raw_data=raw_data,
            n=last_run['n'],
            dot_size=dot_input.value,
            color_list=current_colors,
            name_list=engine_names,
            use_background=True,
            target_Qs=engine_targets,
            heatmap_cmap=cmap_select.value,
            advanced_target_Qs=last_run.get('engine_advanced_targets', {}),
            distribution_targets=last_run.get('engine_distribution_targets', {}),)

        # Closes figures as soon as a second simulation is started, so they don't clog the memory
        old_figs = last_run.get('figs')
        if old_figs:
            plt.close(old_figs['surface'])
            plt.close(old_figs['prob'])
            plt.close(old_figs['loss'])
            plt.close(old_figs['q_dist'])
            plt.close(old_figs['history'])
            if old_figs.get('adv_history') is not None:
                plt.close(old_figs['adv_history'])
            for title, hm in old_figs['heatmaps']:
                plt.close(hm)

        
        # Stash the figures and Q values so the export buttons can reuse them
        last_run['figs'] = {'surface': fig_surface, 'prob': fig_prob, 'loss': fig_loss, 'heatmaps': heatmap_figs, 'q_dist': fig_q_dist, 'history': fig_history, 'adv_history': fig_adv_history,}
        last_run['local_qs'] = local_qs
        last_run['local_qs_advanced'] = local_qs_advanced
        
        # Stats panel
        stats_area.clear()
        with stats_area, ui.card().classes('w-full p-4 gap-2').props(CARD_PROPS).style(CARD_STYLE):
            ui.label('Simulation Complete!').classes('text-lg font-bold text-positive')
            ui.label(f"Final Simulation Statistics — {last_run['compute_time']:.2f}s").classes('text-md font-semibold mt-2')
            for pair in last_run['sim_stats']:
                ui.label(f"Target Pair: {pair['spA']} | {pair['spB']}").classes('font-medium mt-1')
                with ui.row().classes('gap-8 flex-wrap mb-1'):
                    _metric(f"Yield ({pair['spA']})", f"{pair['yA']:.3f}")
                    _metric(f"Cond. Yield ({pair['spA']}|{pair['spB']})", f"{pair['yA_in_B']:.3f}")
                    _metric('Target Q', f"{pair['target_q']:.3f}")
                    q_diff = pair['achieved_q'] - pair['target_q']
                    _metric('Achieved Q', f"{pair['achieved_q']:.3f} ({q_diff:+.3f})")
            for pair in last_run.get('adv_sim_stats', []):
                ui.label(f"Target Pair (Advanced): {pair['spA']} | {pair['spB']}").classes('font-medium mt-1')
                with ui.row().classes('gap-8 flex-wrap mb-1'):
                    _metric('Average Q', f"{pair['standard_style_q']:.3f}")
                    for entry in pair['per_n']:
                        q_diff = entry['achieved_q'] - entry['target_q']
                        _metric(f"N={entry['N']}", f"{entry['achieved_q']:.3f} (target {entry['target_q']:.3f}, {q_diff:+.3f})")
                        
            for dist in last_run.get('dist_sim_stats', []):
                ui.label(f"Target Distribution: {dist['species']}").classes('font-medium mt-1')
                with ui.row().classes('gap-8 flex-wrap mb-1'):
                    for entry in dist['per_n']:
                        p_diff = entry['achieved_p'] - entry['target_p']
                        _metric(f"N={entry['N']}", f"{entry['achieved_p']:.4f} (target {entry['target_p']:.4f}, {p_diff:+.4f})")

            ui.label('Thermodynamics & Swap Statistics').classes('text-md font-semibold mt-2')
            with ui.row().classes('gap-8 flex-wrap mb-1'):
                _metric('Accepted (Lower Loss)', f"{swap_stats['accepted_good']:,}")
                _metric('Accepted (Thermal Jump)', f"{swap_stats['accepted_bad']:,}")
                _metric('Rejected (Higher Loss)', f"{swap_stats['rejected']:,}")
                _metric('Skipped (Identical Ions)', f"{swap_stats['skipped']:,}")
                _metric('Random Seed', f"{last_run['seed']}")

        # Surface map
        surface_area.clear()
        with surface_area, ui.card().classes('w-full p-4').props(CARD_PROPS).style(CARD_STYLE):
            ui.label('Simulated Surface Map').classes('text-lg font-semibold mb-2')
            ui.image(fig_to_data_url(fig_surface, resolution=100)).classes('w-full')

        # Remaining plots, in a 2-column grid
        other_plots_area.clear()
        with other_plots_area:
            _plot_tile('Probability Distributions', fig_prob)
            _plot_tile('Loss and Temperature', fig_loss)
            with ui.card().classes('p-4').props(CARD_PROPS).style(CARD_STYLE + ' min-width: 420px; max-width: 48%; flex: 1 1 420px;'):
                ui.label('Q Distributions').classes('font-semibold mb-1')
                ui.plotly(_build_qdist_plotly_figure(local_qs, local_qs_advanced, current_colors, engine_names)).classes('w-full h-96')
            _plot_tile('Q History', fig_history)
            if fig_adv_history is not None:
                _plot_tile('Advanced Q History', fig_adv_history)
            for title, hm in heatmap_figs:
                _plot_tile(title, hm)

        # Export section
        export_area.clear()
        with export_area, ui.card().classes('w-full p-4 gap-2').props(CARD_PROPS).style(CARD_STYLE):
            ui.label('Export Results').classes('text-lg font-semibold mb-1')

            async def download_data_zip(): #In a different thread as well
                data = await run.io_bound(_build_data_export_zip)
                ui.download(data, 'MCARS_Data_Export.zip')

            ui.button('Download Raw Data', on_click=download_data_zip, color='primary').props('text-color=white').style(f'border-radius: {RADIUS_BUTTONS};')

            master_checkbox = ui.checkbox('Compile Master ZIP (Data + Images)')
            master_button = ui.button('Download All', color=None).props('outline').style(f'border-radius: {RADIUS_BUTTONS};')
            master_button.bind_visibility_from(master_checkbox, 'value')

            async def download_master_zip():
                data = await run.io_bound(_build_master_export_zip) # Uses multihreading now
                ui.download(data, 'MCARS_Master_Export.zip')

            master_button.on_click(download_master_zip)

        refresh_button.enable()

    def _metric(label, value):
        with ui.column().classes('items-start'):
            ui.label(label).classes('text-xs opacity-70 uppercase tracking-wide')
            ui.label(str(value)).classes('text-lg font-bold')

    def _plot_tile(title, fig):
        with ui.card().classes('p-4').props(CARD_PROPS).style(CARD_STYLE + ' min-width: 420px; max-width: 48%; flex: 1 1 420px;'):
            ui.label(title).classes('font-semibold mb-1')
            ui.image(fig_to_data_url(fig, resolution=80)).classes('w-full')

    # ===========
    # DATA EXPORT
    # ===========

    def _assemble_export_dataframes():
        raw_data = last_run['raw_data']
        spot_counts, final_qs, sim_stats, coords, colors_int, spot_centers, h_steps, h_losses, h_temps, h_qs, h_swaps, swap_stats, adv_sim_stats, h_adv_qs, dist_sim_stats = raw_data[:15]  # index 15 is the seed
        engine_names = last_run['engine_names']
        engine_targets = last_run['engine_targets']
        total_probes = spot_counts.shape[0]

        # Raw heatmap data (x, y, local Q) per pair
        heatmap_xyz_dfs = {}
        for (nA, nB), (q_vals, mask_B) in last_run.get('local_qs', {}).items():
            heatmap_xyz_dfs[(nA, nB)] = pd.DataFrame({'X': spot_centers[mask_B, 0], 'Y': spot_centers[mask_B, 1], 'Local_Q': q_vals,})
        for (nA, nB, n_val), (q_vals, mask_N) in last_run.get('local_qs_advanced', {}).items():
            heatmap_xyz_dfs[(nA, nB, n_val)] = pd.DataFrame({'X': spot_centers[mask_N, 0], 'Y': spot_centers[mask_N, 1], 'Local_Q': q_vals,})
        
        # Probability distributions P(N) per species
        prob_data = {}
        for idx, name in enumerate(engine_names):
            u, f = np.unique(spot_counts[:, idx], return_counts=True)
            freq_map = dict(zip(u, f / total_probes))
            prob_data[f"P(N)_{name}"] = freq_map
        observed_counts = set(k for name in engine_names for k in np.unique(spot_counts[:, engine_names.index(name)]))
        engine_distribution_targets = last_run.get('engine_distribution_targets', {})
        target_n_values = set()
        for per_n_targets in engine_distribution_targets.values():
            for n_val, target_p in enumerate(per_n_targets):
                if target_p is not None:
                    target_n_values.add(n_val)
        all_counts = sorted(observed_counts | target_n_values)

        df_prob = pd.DataFrame({"N": all_counts})
        for col_name, freq_map in prob_data.items():
            df_prob[col_name] = df_prob["N"].map(freq_map).fillna(0.0)

        for name, per_n_targets in engine_distribution_targets.items():
            target_map = {n_val: target_p for n_val, target_p in enumerate(per_n_targets) if target_p is not None}
            # Left as NaN where no target was given for that N — NaN
            # correctly means "no target set here", which is genuinely
            # different from a target of exactly 0.0, so unlike the
            # achieved columns above, this is NOT filled to zero.
            df_prob[f"Target_P(N)_{name}"] = df_prob["N"].map(target_map)

        # Yields (independent & conditional)
        yield_labels, yield_values = [], []
        for idx, name in enumerate(engine_names):
            yield_labels.append(f"Independent_{name}")
            yield_values.append(np.mean(spot_counts[:, idx]))
        for (nA, nB) in engine_targets.keys():
            iA, iB = engine_names.index(nA), engine_names.index(nB)
            mask_B = spot_counts[:, iB] > 0
            yA_in_B = np.mean(spot_counts[mask_B, iA]) if np.sum(mask_B) > 0 else 0.0
            yield_labels.append(f"Dependent_{nA}_given_{nB}")
            yield_values.append(yA_in_B)
        df_yield = pd.DataFrame({"Metric": yield_labels, "Value": yield_values})

        # Full annealing history log
        df_history = pd.DataFrame({
            "Step": h_steps, "Loss": h_losses, "Temperature": h_temps,
            "Interval_Accepted_Good": h_swaps[:, 0], "Interval_Accepted_Bad": h_swaps[:, 1],
            "Interval_Rejected": h_swaps[:, 2], "Interval_Skipped": h_swaps[:, 3],
        })
        for idx, (nA, nB) in enumerate(engine_targets.keys()):
            df_history[f"Q({nA}|{nB})"] = h_qs[:, idx]
        engine_advanced_targets = last_run.get('engine_advanced_targets', {})
        num_standard = len(engine_targets)
        for offset, (nA, nB) in enumerate(engine_advanced_targets.keys()):
            pair_idx = num_standard + offset
            for n_val, target_q in enumerate(engine_advanced_targets[(nA, nB)]):
                if target_q is not None:
                    df_history[f"Q({nA}|{nB}, N={n_val})"] = h_adv_qs[:, pair_idx, n_val]

        # Local Q value distributions
        df_q_hist = pd.DataFrame()
        for (nA, nB) in engine_targets.keys():
            q_vals, mask_B = last_run.get('local_qs', {}).get((nA, nB), (np.array([]), np.array([], dtype=bool)))
            if len(q_vals) > 0:
                min_q = math.floor(np.min(q_vals) * 20) / 20
                max_q = math.ceil(np.max(q_vals) * 20) / 20
                bins = np.arange(min_q, max_q + 0.05, 0.05)
                counts, edges = np.histogram(q_vals, bins=bins)
                probabilities = counts / len(q_vals)
                bin_labels = [f"{edges[j]:.2f} - {edges[j + 1]:.2f}" for j in range(len(counts))]
                temp_df = pd.DataFrame({f"Bin_Range_{nA}|{nB}": bin_labels, f"Probability_{nA}|{nB}": probabilities})
                df_q_hist = pd.concat([df_q_hist, temp_df], axis=1)

        for (nA, nB, n_val), (q_vals, mask_N) in last_run.get('local_qs_advanced', {}).items():
            if len(q_vals) > 0:
                min_q = math.floor(np.min(q_vals) * 20) / 20
                max_q = math.ceil(np.max(q_vals) * 20) / 20
                bins = np.arange(min_q, max_q + 0.05, 0.05)
                counts, edges = np.histogram(q_vals, bins=bins)
                probabilities = counts / len(q_vals)
                bin_labels = [f"{edges[j]:.2f} - {edges[j + 1]:.2f}" for j in range(len(counts))]
                temp_df = pd.DataFrame({f"Bin_Range_{nA}|{nB}_N{n_val}": bin_labels, f"Probability_{nA}|{nB}_N{n_val}": probabilities})
                df_q_hist = pd.concat([df_q_hist, temp_df], axis=1)
        
        # Plain-text final report
        report_lines = [
            "MCARS Simulation Final Report",
            "=============================",
            f"Total Simulation Time: {last_run['compute_time']:.2f} seconds",
            f"Total Iterations: {last_run['iterations']:,}",
            f"Random Seed: {last_run['seed']}",
            f"Accepted Swaps (Lower Loss): {swap_stats['accepted_good']:,}",
            f"Accepted Swaps (Thermal Jump): {swap_stats['accepted_bad']:,}",
            f"Rejected Swaps: {swap_stats['rejected']:,}",
            f"Skipped Steps: {swap_stats['skipped']:,}",
            "-----------------------------\n",]
        
        # Prints Q data, target and achieved
        for pair in last_run['sim_stats']:
            target, achieved = pair['target_q'], pair['achieved_q']
            discrepancy = achieved - target
            error_pct = (abs(discrepancy) / target) * 100 if target != 0 else 0.0
            report_lines.append(f"Pair ({pair['spA']} | {pair['spB']})")
            report_lines.append(f"  Target Q:      {target:.4f}")
            report_lines.append(f"  Achieved Q:    {achieved:.4f}")
            report_lines.append(f"  Discrepancy:   {discrepancy:+.4f} ({error_pct:.2f}% error)\n")
            
        # Same for advanced Q data  
        for pair in last_run.get('adv_sim_stats', []):
            report_lines.append(f"Pair ({pair['spA']} | {pair['spB']}) — Advanced")
            for entry in pair['per_n']:
                target, achieved = entry['target_q'], entry['achieved_q']
                discrepancy = achieved - target
                error_pct = (abs(discrepancy) / target) * 100 if target != 0 else 0.0
                report_lines.append(f"  N={entry['N']}:")
                report_lines.append(f"    Target Q:      {target:.4f}")
                report_lines.append(f"    Achieved Q:    {achieved:.4f}")
                report_lines.append(f"    Discrepancy:   {discrepancy:+.4f} ({error_pct:.2f}% error)")
            report_lines.append("")
            
        # Prints advanced probability distrivutions    
        for dist in last_run.get('dist_sim_stats', []):
            report_lines.append(f"Species ({dist['species']}) — Target Distribution")
            for entry in dist['per_n']:
                target, achieved = entry['target_p'], entry['achieved_p']
                discrepancy = achieved - target
                error_pct = (abs(discrepancy) / target) * 100 if target != 0 else 0.0
                report_lines.append(f"  N={entry['N']}:")
                report_lines.append(f"    Target P(N):      {target:.4f}")
                report_lines.append(f"    Achieved P(N):    {achieved:.4f}")
                report_lines.append(f"    Discrepancy:      {discrepancy:+.4f} ({error_pct:.2f}% error)")
            report_lines.append("")
        final_report_text = "\n".join(report_lines)
        config = current_config_dict()
        config['seed'] = last_run['seed']  # Export the seed that was actually used, so the run can be reproduced
        param_json = json.dumps(config, indent=4)

        return {'df_prob': df_prob, 'heatmap_xyz_dfs': heatmap_xyz_dfs, 'df_yield': df_yield, 'df_history': df_history,
            'df_q_hist': df_q_hist, 'final_report_text': final_report_text, 'param_json': param_json, }

    def _build_data_export_zip() -> bytes:
        d = _assemble_export_dataframes()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("MCARS_Final_Report.txt", d['final_report_text'])
            zf.writestr("mcars_parameters.json", d['param_json'])
            zf.writestr("data_history.csv", d['df_history'].to_csv(index=False))
            zf.writestr("data_probability_distributions.csv", d['df_prob'].to_csv(index=False))
            zf.writestr("data_yields.csv", d['df_yield'].to_csv(index=False))
            zf.writestr("data_local_q_distributions.csv", d['df_q_hist'].to_csv(index=False))
            for key, df_xyz in d['heatmap_xyz_dfs'].items():
                if len(key) == 3:
                    nA, nB, n_val = key
                    fname = f"heatmap_xyz_{nA}_{nB}_N{n_val}.csv"
                else:
                    nA, nB = key
                    fname = f"heatmap_xyz_{nA}_{nB}.csv"
                zf.writestr(fname, df_xyz.to_csv(index=False))
        buf.seek(0)
        return buf.read()

    def _build_master_export_zip() -> bytes:
        d = _assemble_export_dataframes()
        figs = last_run['figs']
        plot_format = 'pdf' if pdf_switch.value else 'png'

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("MCARS_Final_Report.txt", d['final_report_text'])
            zf.writestr("mcars_parameters.json", d['param_json'])
            zf.writestr("data_history.csv", d['df_history'].to_csv(index=False))
            zf.writestr("data_probability_distributions.csv", d['df_prob'].to_csv(index=False))
            zf.writestr("data_yields.csv", d['df_yield'].to_csv(index=False))
            zf.writestr("data_local_q_distributions.csv", d['df_q_hist'].to_csv(index=False))
            zf.writestr("surface_map.png", convert_fig_to_bytes(figs['surface'], fmt="png", resolution=400))
            for key, df_xyz in d['heatmap_xyz_dfs'].items():
                if len(key) == 3:
                    nA, nB, n_val = key
                    fname = f"heatmap_xyz_{nA}_{nB}_N{n_val}.csv"
                else:
                    nA, nB = key
                    fname = f"heatmap_xyz_{nA}_{nB}.csv"
                zf.writestr(fname, df_xyz.to_csv(index=False))
            zf.writestr(f"probability_distributions.{plot_format}", convert_fig_to_bytes(figs['prob'], fmt=plot_format, resolution=250))
            zf.writestr(f"loss_history.{plot_format}", convert_fig_to_bytes(figs['loss'], fmt=plot_format, resolution=250))
            zf.writestr(f"Q_distributions.{plot_format}", convert_fig_to_bytes(figs['q_dist'], fmt=plot_format, resolution=250))
            zf.writestr(f"Q_history.{plot_format}", convert_fig_to_bytes(figs['history'], fmt=plot_format, resolution=250))
            if figs.get('adv_history') is not None:
                zf.writestr(f"Advanced_Q_history.{plot_format}", convert_fig_to_bytes(figs['adv_history'], fmt=plot_format, resolution=250))
            for title, hm in figs['heatmaps']:
                safe_title = title.replace('|', '_').replace(', ', '_').replace(' ', '_').replace('=', '')
                zf.writestr(f"{safe_title}.png", convert_fig_to_bytes(hm, fmt="png", resolution=300))
        buf.seek(0)
        return buf.read()

    # ==============
    # RUN SIMULATION
    # ==============

    async def run_simulation():
        if not target_qs:
            ui.notify('Add at least one target Q pair first.', type='warning')
            return
        if not n_input.value or int(n_input.value) % 2 != 0:
            ui.notify('Grid size must be an even number (the hex lattice only wraps correctly with an even number of rows).', type='warning')
            return

        run_button.disable()
        refresh_button.disable()
        spinner.visible = True
        status_label.text = 'Running MCARS engine...'

        engine_names = [sp['name'] for sp in species_list]
        engine_colors_snapshot = [sp['color'] for sp in species_list]
        engine_ratios = [sp['ratio'] for sp in species_list]
        engine_targets = {(p['sp1_name'], p['sp2_name']): p['target'] for p in target_qs if not p.get('advanced')}
        
        engine_distribution_targets = {}
        for d in distribution_targets_list:
            per_n_list = [None] * NUM_N_BINS
            for n_val, target_p in d['per_n'].items():
                per_n_list[n_val] = target_p
            engine_distribution_targets[d['species_name']] = per_n_list

        engine_advanced_targets = {}
        for p in target_qs:
            if p.get('advanced'):
                per_n_list = [None] * NUM_N_BINS
                for n_val, target_q in p['per_n'].items():
                    per_n_list[n_val] = target_q
                engine_advanced_targets[(p['sp1_name'], p['sp2_name'])] = per_n_list

        try:
            start_time = time.perf_counter()
            raw_data = await run.cpu_bound( #run.cpu_bound runs the simulation in another thread, keeping the website responsive
                run_mcars_math,
                n=int(n_input.value),
                name_list=engine_names,
                use_background=True,
                ratios=engine_ratios,
                radius=radius_input.value,
                target_Qs=engine_targets,
                iterations=int(iter_input.value),
                initial_temp=init_temp_input.value,
                final_temp=final_temp_input.value,
                seed=int(seed_input.value) if seed_input.value is not None else None,
                advanced_target_Qs=engine_advanced_targets,
                distribution_targets=engine_distribution_targets,)
            compute_time = time.perf_counter() - start_time

            last_run.clear()
            last_run.update({
                'raw_data': raw_data,
                'sim_stats': raw_data[2],
                'swap_stats': raw_data[11],
                'engine_names': engine_names,
                'engine_colors_snapshot': engine_colors_snapshot,
                'engine_advanced_targets': engine_advanced_targets,
                'adv_sim_stats': raw_data[12],
                'engine_targets': engine_targets,
                'compute_time': compute_time,
                'n': int(n_input.value),
                'iterations': int(iter_input.value),
                'seed': raw_data[15],
                'engine_distribution_targets': engine_distribution_targets,
                'dist_sim_stats': raw_data[14],
            })

            status_label.text = 'Generating plots...'
            await render_results()
            status_label.text = 'Done.'

        except Exception as e:
            ui.notify(f'Simulation failed: {e}', type='negative')
            status_label.text = 'Error — see notification.'
        finally:
            spinner.visible = False
            run_button.enable()
            if last_run:
                refresh_button.enable()

    run_button.on_click(run_simulation)
    refresh_button.on_click(render_results)

# Prevents the multithread to start another run after finishing
# Starts with port 8080 and searches for another port if 8080 is not free
def is_port_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('', port))
            return True
        except OSError:
            return False
            
def find_free_port(preferred=8080, search_range=100):
    for port in range(preferred, preferred + search_range):
        if is_port_free(port):
            return port
    raise RuntimeError(f"Could not find a free port between {preferred} and {preferred + search_range}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MCARS — Monte Carlo Annealing for the Reconstruction of Surfaces')
    parser.add_argument('--port', type=int, default=None, help='Use this exact port. If not given, automatically finds a free port starting from 8080')
    args = parser.parse_args()

    if args.port is not None:
        if not is_port_free(args.port):
            raise RuntimeError(f"Port {args.port} is already in use — choose a different one, or omit --port to auto-select a free one.")
        port = args.port
        print(f"Starting MCARS on the requested port {port} — open http://localhost:{port} in your browser.")
    else:
        port = find_free_port()
        print(f"Starting MCARS on port {port} — open http://localhost:{port} in your browser.")

    ui.run(title='MCARS', reload=False, port=port, show=False, reconnect_timeout=300000)