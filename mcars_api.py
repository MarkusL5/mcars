"""Job API so other programs (such as SAMPI) can send MCARS fits to a server, for example a DGX Spark over Tailscale.

Importing this module adds /api routes to the NiceGUI app that main.py serves, so the dashboard and the API share
one port (8080 in the Docker image). Fits run in a pool of worker processes, one CPU core each, and their results
are written to disk with the same layout as mcars_cli.py.

Endpoints (all JSON unless noted):
    GET  /api/health                      workers, queued and running job counts
    POST /api/jobs                        body = mcars_parameters.json; optional ?seeds=K (K runs, consecutive seeds)
                                          and ?name=<label>. Returns the job id(s)
    GET  /api/jobs                        all jobs, newest first
    GET  /api/jobs/{id}                   status; once done, also the results summary
    GET  /api/jobs/{id}/results.zip       every output file of a finished job (zip)
    GET  /api/jobs/{id}/files/{name}      one output file, e.g. surface_map.png

Example from a Windows lab PC (curl ships with Windows 10 and 11):
    curl -X POST --data-binary @mcars_parameters.json -H "Content-Type: application/json" http://spark:8080/api/jobs
    curl http://spark:8080/api/jobs/<id>
    curl -o results.zip http://spark:8080/api/jobs/<id>/results.zip

Settings (environment variables):
    MCARS_JOBS_DIR    where job folders are kept (default ./mcars_jobs; mount a volume here in Docker)
    MCARS_WORKERS     fits run at once (default: number of CPU cores)
    MCARS_API_TOKEN   if set, every request needs the header  X-MCARS-Token: <token>
"""
import io
import json
import multiprocessing
import os
import re
import secrets
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, Response
from nicegui import app

import mcars_cli

JOBS_DIR = Path(os.environ.get('MCARS_JOBS_DIR', 'mcars_jobs')).resolve()
WORKERS = int(os.environ.get('MCARS_WORKERS', os.cpu_count() or 1))
TOKEN = os.environ.get('MCARS_API_TOKEN') or None
MAX_SEEDS = 64
MAX_BODY_BYTES = 5_000_000

_pool = None
_pool_lock = threading.Lock()
_ID_RE = re.compile(r'^[A-Za-z0-9_-]{1,80}$')


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            # spawn, not fork: the web server runs threads, and forking a threaded process can deadlock
            _pool = ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context('spawn'))
        return _pool


def _check_token(request: Request):
    if TOKEN and not secrets.compare_digest(request.headers.get('X-MCARS-Token', ''), TOKEN):
        raise HTTPException(status_code=401, detail='Missing or wrong X-MCARS-Token header.')


def _job_dir(job_id: str) -> Path:
    if not _ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail='No such job.')
    d = JOBS_DIR / job_id
    if not (d / 'status.json').exists():
        raise HTTPException(status_code=404, detail='No such job.')
    return d


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _job_info(d: Path, with_results=False):
    status = _read_json(d / 'status.json') or {'state': 'unknown'}
    info = {'id': d.name, **{k: v for k, v in status.items() if k not in ('traceback', 'pid')}}
    if with_results and status.get('state') == 'done':
        info['results'] = _read_json(d / 'results.json')
    if with_results and status.get('state') == 'failed':
        info['traceback'] = status.get('traceback')
    return info


def _mark_failed(d: Path, exc: BaseException):
    """A worker that crashed hard (killed, out of memory) never writes its own failed status; do it here."""
    status = _read_json(d / 'status.json') or {}
    if status.get('state') in ('queued', 'running'):
        status.update({'state': 'failed', 'error': f'Worker stopped: {type(exc).__name__}: {exc}',
                       'finished': datetime.now(timezone.utc).isoformat(timespec='seconds')})
        mcars_cli._write_json(d / 'status.json', status)


def _submit(d: Path, seed):
    future = _get_pool().submit(mcars_cli.run_one, d / 'parameters_submitted.json', d, seed, None, 'png', 'inferno')

    def done(fut):
        exc = fut.exception()
        if exc is not None:
            _mark_failed(d, exc)
    future.add_done_callback(done)


def _recover_unfinished():
    """Jobs left queued or running when the server stopped will never finish; say so instead of leaving them hanging."""
    if not JOBS_DIR.exists():
        return
    for d in JOBS_DIR.iterdir():
        status = _read_json(d / 'status.json')
        if status and status.get('state') in ('queued', 'running'):
            status.update({'state': 'failed', 'error': 'Server restarted before this job finished. Submit it again.'})
            mcars_cli._write_json(d / 'status.json', status)


@app.get('/api/health')
def api_health(request: Request):
    _check_token(request)
    states = [(_read_json(d / 'status.json') or {}).get('state') for d in JOBS_DIR.iterdir()] if JOBS_DIR.exists() else []
    return {'ok': True, 'workers': WORKERS, 'queued': states.count('queued'), 'running': states.count('running'),
            'cpu_count': os.cpu_count()}


@app.post('/api/jobs')
async def api_submit(request: Request, seeds: int = 1, name: str = ''):
    _check_token(request)
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise HTTPException(status_code=413, detail='Parameters file is too large.')
    try:
        params = json.loads(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f'Body is not valid JSON: {exc}')
    try:
        mcars_cli.parse_parameters(params)  # Reject a bad file now, not minutes later in a worker
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not 1 <= seeds <= MAX_SEEDS:
        raise HTTPException(status_code=400, detail=f'seeds must be between 1 and {MAX_SEEDS}.')

    label = re.sub(r'[^A-Za-z0-9_-]', '_', name)[:40]
    stamp = time.strftime('%Y%m%d-%H%M%S')
    if seeds > 1:
        base = params.get('seed')
        base = int(base) if base is not None else secrets.randbelow(2**31 - 1 - MAX_SEEDS)
        seed_list = [base + k for k in range(seeds)]
    else:
        seed_list = [None]  # None = use the file's seed, or draw a new one

    jobs = []
    for seed in seed_list:
        job_id = '-'.join(p for p in (stamp, label, secrets.token_hex(3)) if p)
        d = JOBS_DIR / job_id
        d.mkdir(parents=True)
        (d / 'parameters_submitted.json').write_text(json.dumps(params, indent=4))
        mcars_cli._write_json(d / 'status.json', {
            'state': 'queued', 'name': name, 'seed_requested': seed,
            'submitted': datetime.now(timezone.utc).isoformat(timespec='seconds')})
        _submit(d, seed)
        jobs.append({'id': job_id, 'status_url': f'/api/jobs/{job_id}',
                     'results_url': f'/api/jobs/{job_id}/results.zip'})
    return {'jobs': jobs}


@app.get('/api/jobs')
def api_list(request: Request):
    _check_token(request)
    if not JOBS_DIR.exists():
        return {'jobs': []}
    dirs = sorted((d for d in JOBS_DIR.iterdir() if (d / 'status.json').exists()), key=lambda d: d.name, reverse=True)
    return {'jobs': [_job_info(d) for d in dirs]}


@app.get('/api/jobs/{job_id}')
def api_status(job_id: str, request: Request):
    _check_token(request)
    return _job_info(_job_dir(job_id), with_results=True)


@app.get('/api/jobs/{job_id}/results.zip')
def api_results_zip(job_id: str, request: Request):
    _check_token(request)
    d = _job_dir(job_id)
    if (_read_json(d / 'status.json') or {}).get('state') != 'done':
        raise HTTPException(status_code=409, detail='Job is not finished.')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(d.iterdir()):
            if f.is_file() and not f.name.endswith('.tmp'):
                zf.write(f, f.name)
    return Response(buf.getvalue(), media_type='application/zip',
                    headers={'Content-Disposition': f'attachment; filename="{job_id}.zip"'})


@app.get('/api/jobs/{job_id}/files/{file_name}')
def api_file(job_id: str, file_name: str, request: Request):
    _check_token(request)
    d = _job_dir(job_id)
    f = (d / file_name).resolve()
    if f.parent != d.resolve() or not f.is_file():
        raise HTTPException(status_code=404, detail='No such file.')
    return FileResponse(f)


# Worker processes are started with spawn, which imports main.py (and so this module) again; only the server process
# may touch the job folder here, or each new worker would mark the running jobs as failed.
if multiprocessing.current_process().name == 'MainProcess':  # parent_process() is still None while spawn imports main
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    _recover_unfinished()
    app.on_shutdown(lambda: _pool.shutdown(wait=False, cancel_futures=True) if _pool else None)
