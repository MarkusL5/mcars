"""Run MCARS without the web dashboard.

Reads the same mcars_parameters.json the dashboard saves and loads, runs the
annealer, and writes the results to a folder. Meant for batch runs on a server
(such as a DGX Spark) and for other programs, such as SAMPI, that hand MCARS a
parameters file and collect the results.

Examples:
    python mcars_cli.py run examples/PAG/PAG_5_5.json --out results
    python mcars_cli.py run sample1.json sample2.json --out results --jobs 8
    python mcars_cli.py run params.json --out results --seeds 5 --jobs 5

Each run gets its own folder, results/<parameters file name>[_seed<N>]/, holding:
    status.json                 "running" while it runs, then "done" or "failed"
    results.json                machine-readable summary (seed, time, achieved vs target)
    MCARS_Final_Report.txt      the same report the dashboard writes
    mcars_parameters.json       the parameters actually used, including the seed
    data_history.csv, data_yields.csv, data_probability_distributions.csv
    surface.npz                 lattice coordinates and species index of every site
    *.png / *.pdf               the dashboard's plots, unless --plots none

Another program can start a run and watch status.json to know when it is done.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from MCARS_advanced import NUM_N_BINS

PLOT_DPI = 250
HEATMAP_DPI = 300


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _write_json(path, data):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(data, indent=4, default=_json_default))
    os.replace(tmp, path)  # Atomic, so a program polling the file never reads half of it


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'Not JSON serializable: {type(obj)}')


def _per_n_list(per_n):
    """{'0': q0, '3': q3} -> [q0, None, None, q3, None, ...] as the engine expects."""
    out = [None] * NUM_N_BINS
    for n_str, value in per_n.items():
        n_val = int(n_str)
        if not 0 <= n_val < NUM_N_BINS:
            raise ValueError(f'N={n_val} is outside the supported range 0..{NUM_N_BINS - 1}')
        out[n_val] = value
    return out


def parse_parameters(params):
    """Turn a dashboard parameters dict into run_mcars_math arguments. Mirrors the dashboard's loader."""
    species = params.get('species', [])
    if not species:
        raise ValueError('The parameters file defines no species.')
    names = [sp.get('name', 'Unnamed') for sp in species]
    if len(set(names)) != len(names):
        raise ValueError('Species names must be unique.')
    known = set(names)

    def check(name):
        if name not in known:
            raise ValueError(f'Target refers to species "{name}", which is not in the species list.')
        return name

    target_qs, advanced_qs = {}, {}
    for t in params.get('targets', []):
        sp1 = check(t.get('sp1_name', t.get('sp1')))
        sp2 = check(t.get('sp2_name', t.get('sp2')))
        if t.get('advanced'):
            advanced_qs[(sp1, sp2)] = _per_n_list(t.get('per_n', {}))
        else:
            target_qs[(sp1, sp2)] = float(t.get('target', 1.0))
    if not target_qs and not advanced_qs:
        raise ValueError('The parameters file defines no target Q pairs.')

    distribution = {}
    for d in params.get('distribution_targets', []):
        distribution[check(d['species_name'])] = _per_n_list(d.get('per_n', {}))

    n = int(params.get('grid_size_n', 1000))
    if n % 2 != 0:
        raise ValueError(f'grid_size_n must be even (got {n}); the hex lattice only wraps with an even number of rows.')

    return {
        'n': n,
        'name_list': names,
        'color_list': [sp.get('color', '#56B4E9') for sp in species],
        'ratios': [float(sp.get('ratio', 1.0)) for sp in species],
        'radius': float(params.get('radius', 2.5)),
        'iterations': int(params.get('iterations', 1_000_000)),
        'initial_temp': params.get('initial_temp'),
        'final_temp': params.get('final_temp'),
        'seed': params.get('seed'),
        'dot_size': params.get('dot_size', 0.64),
        'target_Qs': target_qs,
        'advanced_target_Qs': advanced_qs,
        'distribution_targets': distribution,
    }


def _report_text(cfg, seed, compute_time, swap_stats, sim_stats, adv_sim_stats, dist_sim_stats):
    """Same layout as the dashboard's MCARS_Final_Report.txt."""
    lines = [
        'MCARS Simulation Final Report',
        '=============================',
        f'Total Simulation Time: {compute_time:.2f} seconds',
        f"Total Iterations: {cfg['iterations']:,}",
        f'Random Seed: {seed}',
        f"Accepted Swaps (Lower Loss): {swap_stats['accepted_good']:,}",
        f"Accepted Swaps (Thermal Jump): {swap_stats['accepted_bad']:,}",
        f"Rejected Swaps: {swap_stats['rejected']:,}",
        f"Skipped Steps: {swap_stats['skipped']:,}",
        '-----------------------------\n',
    ]

    def entry(label, target, achieved, indent):
        disc = achieved - target
        pct = abs(disc) / target * 100 if target != 0 else 0.0
        pad = ' ' * indent
        return [f'{pad}Target {label}:      {target:.4f}', f'{pad}Achieved {label}:    {achieved:.4f}',
                f'{pad}Discrepancy:   {disc:+.4f} ({pct:.2f}% error)']

    for pair in sim_stats:
        lines.append(f"Pair ({pair['spA']} | {pair['spB']})")
        lines += entry('Q', pair['target_q'], pair['achieved_q'], 2)
        lines.append('')
    for pair in adv_sim_stats:
        lines.append(f"Pair ({pair['spA']} | {pair['spB']}) — Advanced")
        for e in pair['per_n']:
            lines.append(f"  N={e['N']}:")
            lines += entry('Q', e['target_q'], e['achieved_q'], 4)
        lines.append('')
    for dist in dist_sim_stats:
        lines.append(f"Species ({dist['species']}) — Target Distribution")
        for e in dist['per_n']:
            lines.append(f"  N={e['N']}:")
            lines += entry('P(N)', e['target_p'], e['achieved_p'], 4)
        lines.append('')
    return '\n'.join(lines)


def _save_plots(out, raw_data, cfg, plot_format, cmap):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from MCARS_base import generate_mcars_plots

    (fig_surface, fig_prob, fig_loss, heatmap_figs, _local_qs, fig_q_dist,
     fig_history, _local_qs_adv, fig_adv_history) = generate_mcars_plots(
        raw_data, cfg['n'], cfg['dot_size'], cfg['color_list'], cfg['name_list'], True, cfg['target_Qs'],
        heatmap_cmap=cmap, advanced_target_Qs=cfg['advanced_target_Qs'],
        distribution_targets=cfg['distribution_targets'])

    fig_surface.savefig(out / 'surface_map.png', dpi=400, bbox_inches='tight')
    for name, fig in [('probability_distributions', fig_prob), ('loss_history', fig_loss),
                      ('Q_distributions', fig_q_dist), ('Q_history', fig_history),
                      ('Advanced_Q_history', fig_adv_history)]:
        if fig is not None:
            fig.savefig(out / f'{name}.{plot_format}', dpi=PLOT_DPI, bbox_inches='tight')
    for title, fig in heatmap_figs:
        safe = title.replace('|', '_').replace(', ', '_').replace(' ', '_').replace('=', '')
        fig.savefig(out / f'{safe}.png', dpi=HEATMAP_DPI, bbox_inches='tight')
    plt.close('all')


def run_one(params_path, out_dir, seed=None, iterations=None, plots='png', cmap='inferno'):
    """Run one parameters file into out_dir. Returns the results dict. Safe to call in a worker process."""
    from MCARS_base import run_mcars_math, estimate_temperature_range

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    status = {}
    if (out / 'status.json').exists():  # Keep what a caller wrote at submit time (name, submitted, ...)
        try:
            status = json.loads((out / 'status.json').read_text())
        except ValueError:
            status = {}
    for stale in ('error', 'traceback', 'finished'):
        status.pop(stale, None)
    status.update({'state': 'running', 'parameters_file': str(params_path), 'started': _now(), 'pid': os.getpid()})
    _write_json(out / 'status.json', status)

    try:
        params = json.loads(Path(params_path).read_text())
        cfg = parse_parameters(params)
        if seed is not None:
            cfg['seed'] = seed
        if cfg['seed'] is None:
            # Draw the seed here: worker processes inherit the parent's random state, so letting each one
            # draw its own would give every run in a batch the same seed
            cfg['seed'] = int.from_bytes(os.urandom(4), 'little') % (2**31 - 1)
        if iterations is not None:
            cfg['iterations'] = int(iterations)

        if cfg['initial_temp'] is None or cfg['final_temp'] is None:
            cfg['initial_temp'], cfg['final_temp'] = estimate_temperature_range(
                cfg['n'], cfg['name_list'], cfg['ratios'], cfg['radius'], cfg['target_Qs'],
                cfg['advanced_target_Qs'], cfg['distribution_targets'])

        start = time.perf_counter()
        raw_data = run_mcars_math(
            n=cfg['n'], name_list=cfg['name_list'], use_background=True, ratios=cfg['ratios'],
            radius=cfg['radius'], target_Qs=cfg['target_Qs'], iterations=cfg['iterations'],
            initial_temp=float(cfg['initial_temp']), final_temp=float(cfg['final_temp']),
            advanced_target_Qs=cfg['advanced_target_Qs'], distribution_targets=cfg['distribution_targets'],
            seed=cfg['seed'])
        compute_time = time.perf_counter() - start

        (spot_counts, final_qs, sim_stats, coords, colors_int, _spot_centers, h_steps, h_losses, h_temps, h_qs,
         h_swaps, swap_stats, adv_sim_stats, h_adv_qs, dist_sim_stats, seed_used) = raw_data
        names = cfg['name_list']
        total_probes = spot_counts.shape[0]

        # Parameters actually used, so the run can be reproduced from the dashboard or this script
        used = dict(params)
        used.update({'seed': int(seed_used), 'iterations': cfg['iterations'],
                     'initial_temp': float(cfg['initial_temp']), 'final_temp': float(cfg['final_temp'])})
        _write_json(out / 'mcars_parameters.json', used)

        (out / 'MCARS_Final_Report.txt').write_text(
            _report_text(cfg, seed_used, compute_time, swap_stats, sim_stats, adv_sim_stats, dist_sim_stats),
            encoding='utf-8')

        history = pd.DataFrame({
            'Step': h_steps, 'Loss': h_losses, 'Temperature': h_temps,
            'Interval_Accepted_Good': h_swaps[:, 0], 'Interval_Accepted_Bad': h_swaps[:, 1],
            'Interval_Rejected': h_swaps[:, 2], 'Interval_Skipped': h_swaps[:, 3]})
        for idx, (nA, nB) in enumerate(cfg['target_Qs'].keys()):
            history[f'Q({nA}|{nB})'] = h_qs[:, idx]
        num_standard = len(cfg['target_Qs'])
        for offset, ((nA, nB), per_n) in enumerate(cfg['advanced_target_Qs'].items()):
            for n_val, target_q in enumerate(per_n):
                if target_q is not None:
                    history[f'Q({nA}|{nB}, N={n_val})'] = h_adv_qs[:, num_standard + offset, n_val]
        history.to_csv(out / 'data_history.csv', index=False)

        yields = [(f'Independent_{name}', float(np.mean(spot_counts[:, i]))) for i, name in enumerate(names)]
        for s in sim_stats:
            yields.append((f"Dependent_{s['spA']}_given_{s['spB']}", float(s['yA_in_B'])))
        pd.DataFrame(yields, columns=['Metric', 'Value']).to_csv(out / 'data_yields.csv', index=False)

        max_n = int(spot_counts.max())
        prob = pd.DataFrame({'N': np.arange(max_n + 1)})
        for i, name in enumerate(names):
            prob[f'P(N)_{name}'] = np.bincount(spot_counts[:, i], minlength=max_n + 1) / total_probes
        prob.to_csv(out / 'data_probability_distributions.csv', index=False)

        np.savez_compressed(out / 'surface.npz', coords=coords, species=colors_int.astype(np.int16),
                            species_names=np.array(names))

        if plots != 'none':
            _save_plots(out, raw_data, cfg, plots, cmap)

        final_loss = float(h_losses[-1]) if len(h_losses) else math.nan
        results = {
            'parameters_file': str(params_path),
            'seed': int(seed_used),
            'iterations': cfg['iterations'],
            'grid_size_n': cfg['n'],
            'radius': cfg['radius'],
            'initial_temp': float(cfg['initial_temp']),
            'final_temp': float(cfg['final_temp']),
            'compute_time_s': round(compute_time, 3),
            'last_logged_loss': final_loss,
            'swap_stats': swap_stats,
            'q_targets': [{'A': s['spA'], 'B': s['spB'], 'target': s['target_q'], 'achieved': float(s['achieved_q']),
                           'yield_A': float(s['yA']), 'yield_A_given_B': float(s['yA_in_B'])} for s in sim_stats],
            'advanced_q_targets': [{'A': p['spA'], 'B': p['spB'],
                                    'per_n': [{'N': e['N'], 'target': float(e['target_q']),
                                               'achieved': float(e['achieved_q'])} for e in p['per_n']]}
                                   for p in adv_sim_stats],
            'distribution_targets': [{'species': d['species'],
                                      'per_n': [{'N': e['N'], 'target': float(e['target_p']),
                                                 'achieved': float(e['achieved_p'])} for e in d['per_n']]}
                                     for d in dist_sim_stats],
        }
        _write_json(out / 'results.json', results)
        status.update({'state': 'done', 'finished': _now(), 'compute_time_s': results['compute_time_s']})
        _write_json(out / 'status.json', status)
        return results

    except Exception as exc:
        status.update({'state': 'failed', 'finished': _now(), 'error': f'{type(exc).__name__}: {exc}',
                       'traceback': traceback.format_exc()})
        _write_json(out / 'status.json', status)
        raise


def _job_list(args):
    jobs = []
    for p in args.parameters:
        stem = Path(p).stem
        if args.seeds > 1:
            base = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), 'little') % (2**31 - args.seeds)
            for k in range(args.seeds):
                jobs.append((p, Path(args.out) / f'{stem}_seed{base + k}', base + k))
        else:
            jobs.append((p, Path(args.out) / stem, args.seed))
    if len({j[1] for j in jobs}) != len(jobs):
        sys.exit('Two parameters files share a name, so their result folders would collide. Rename one.')
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run MCARS without the web dashboard.')
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='Run one or more parameters files.')
    r.add_argument('parameters', nargs='+', help='mcars_parameters.json files (as saved by the dashboard)')
    r.add_argument('--out', default='mcars_results', help='Folder for results (one subfolder per run)')
    r.add_argument('--seed', type=int, default=None, help='Seed to use (overrides the file); first seed with --seeds')
    r.add_argument('--seeds', type=int, default=1, help='Repeat each file with this many consecutive seeds')
    r.add_argument('--iterations', type=int, default=None, help='Override the number of annealing steps')
    r.add_argument('--jobs', type=int, default=1, help='Runs to do at once (each run uses one CPU core)')
    r.add_argument('--plots', choices=['png', 'pdf', 'none'], default='png', help='Plot format, or none')
    r.add_argument('--cmap', default='inferno', help='Matplotlib colormap for the heatmaps')
    args = parser.parse_args(argv)

    jobs = _job_list(args)
    failures = 0
    if args.jobs <= 1 or len(jobs) == 1:
        for params, out, seed in jobs:
            try:
                res = run_one(params, out, seed, args.iterations, args.plots, args.cmap)
                print(f"done   {out}  ({res['compute_time_s']:.1f} s, seed {res['seed']})")
            except Exception as exc:
                failures += 1
                print(f'FAILED {out}: {exc}', file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_one, params, out, seed, args.iterations, args.plots, args.cmap): out
                       for params, out, seed in jobs}
            for fut in as_completed(futures):
                out = futures[fut]
                try:
                    res = fut.result()
                    print(f"done   {out}  ({res['compute_time_s']:.1f} s, seed {res['seed']})")
                except Exception as exc:
                    failures += 1
                    print(f'FAILED {out}: {exc}', file=sys.stderr)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
