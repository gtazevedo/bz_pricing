"""
Motor de particionamento atômico e execução paralela (AFML Cap. 20 — Marcos López de Prado).

Fornece particionamento linear e aninhado (`lin_parts`, `nested_parts`), despacho plano sem
closures (`expand_call`), execução sequencial de depuração (`process_jobs_`), multiprocessamento
e multithreading com balanceamento por `mp_batches` (`process_jobs`, `mp_pandas_obj`) e redução
incremental (`process_jobs_redux`).
"""

import atexit
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import logging
import math
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_THREAD_POOL: Optional[ThreadPoolExecutor] = None
_THREAD_POOL_MAX_WORKERS: int = 0
_THREAD_POOL_LOCK = threading.Lock()
_THREAD_LOCAL = threading.local()


def _shutdown_shared_thread_pool() -> None:
    """Encerra o pool de threads compartilhado no término do interpretador."""
    global _THREAD_POOL, _THREAD_POOL_MAX_WORKERS
    with _THREAD_POOL_LOCK:
        if _THREAD_POOL is not None:
            _THREAD_POOL.shutdown(wait=False)
            _THREAD_POOL = None
            _THREAD_POOL_MAX_WORKERS = 0


atexit.register(_shutdown_shared_thread_pool)


def _get_shared_thread_pool(min_workers: int) -> ThreadPoolExecutor:
    """Obtém ou expande o pool de threads reutilizável para cargas multithread `nogil`."""
    global _THREAD_POOL, _THREAD_POOL_MAX_WORKERS
    req = max(1, int(min_workers))
    with _THREAD_POOL_LOCK:
        if _THREAD_POOL is None or _THREAD_POOL_MAX_WORKERS < req:
            if _THREAD_POOL is not None:
                _THREAD_POOL.shutdown(wait=False)
            cap = max(req, int(os.cpu_count() or 1))
            _THREAD_POOL = ThreadPoolExecutor(max_workers=cap)
            _THREAD_POOL_MAX_WORKERS = cap
        return _THREAD_POOL


def _run_in_shared_pool(job: Dict[str, Any]) -> Any:
    """Sinaliza execução dentro do pool compartilhado para evitar deadlocks em chamadas aninhadas."""
    prev = getattr(_THREAD_LOCAL, "in_shared_pool", False)
    _THREAD_LOCAL.in_shared_pool = True
    try:
        return expand_call(job)
    finally:
        _THREAD_LOCAL.in_shared_pool = prev

_WORKER_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _init_worker_process() -> None:
    """Fixa threads internas de BLAS/OpenMP em 1 por processo para evitar oversubscription."""
    for var in _WORKER_THREAD_ENV_VARS:
        os.environ[var] = "1"
    os.environ["BZ_PRICING_IN_WORKER"] = "1"


def resolve_num_threads(n_jobs: int = 1, allow_nested: bool = False) -> int:
    """Converte `n_jobs` (`-1` usa todos os núcleos disponíveis) em número positivo de trabalhadores."""
    if not allow_nested and os.environ.get("BZ_PRICING_IN_WORKER") == "1":
        return 1
    n = int(n_jobs)
    cpus = max(1, int(os.cpu_count() or 1))
    if n == -1:
        return cpus
    if n < -1:
        return max(1, cpus + 1 + n)
    if n <= 0:
        return 1
    return n


def spawn_seed_sequences(
    seed: Optional[Union[int, np.random.SeedSequence]],
    n_children: int,
) -> List[np.random.SeedSequence]:
    """Deriva `n_children` sementes independentes e determinísticas via `SeedSequence.spawn`."""
    n = max(0, int(n_children))
    if n == 0:
        return []
    base_seq = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    return base_seq.spawn(n)


def lin_parts(num_atoms: int, num_threads: int) -> np.ndarray:
    """
    Particiona `num_atoms` em fronteiras linearmente espaçadas para até `num_threads` moléculas.
    Equivale à função `linParts` de López de Prado (AFML Cap. 20, Snippet 20.5).
    """
    n_atoms = int(num_atoms)
    if n_atoms <= 0:
        return np.array([0], dtype=np.int64)
    n_parts = max(1, min(int(num_threads), n_atoms))
    parts = np.linspace(0, n_atoms, n_parts + 1)
    return np.unique(np.ceil(parts).astype(np.int64))


def nested_parts(
    num_atoms: int,
    num_threads: int,
    upper_triangle: bool = False,
) -> np.ndarray:
    """
    Particiona `num_atoms` equilibrando carga computacional quadrática em laços aninhados
    ou matrizes triangulares (AFML Cap. 20, Snippet 20.6).
    """
    n_atoms = int(num_atoms)
    if n_atoms <= 0:
        return np.array([0], dtype=np.int64)
    n_parts = max(1, min(int(num_threads), n_atoms))
    parts: List[float] = [0.0]
    for _ in range(n_parts):
        disc = 1.0 + 4.0 * (
            parts[-1] ** 2
            + parts[-1]
            + n_atoms * (n_atoms + 1.0) / float(n_parts)
        )
        parts.append((-1.0 + math.sqrt(max(0.0, disc))) / 2.0)
    parts_arr = np.round(parts).astype(np.int64)
    parts_arr[0] = 0
    parts_arr[-1] = n_atoms
    parts_arr = np.unique(np.clip(parts_arr, 0, n_atoms))
    if upper_triangle and len(parts_arr) > 2:
        diffs_desc = np.diff(parts_arr)[::-1]
        parts_arr = np.concatenate([np.array([0], dtype=np.int64), np.cumsum(diffs_desc)])
    return parts_arr


def expand_call(kargs: Dict[str, Any]) -> Any:
    """Despacha uma tarefa encapsulada em dicionário desempacotando `func` e argumentos nomeados."""
    payload = dict(kargs)
    func = payload.pop("func")
    return func(**payload)


def _log_progress(completed: int, total: int, t0: float, task: str) -> None:
    if total <= 0:
        return
    pct = float(completed) / float(total)
    elapsed_min = max(1e-9, (time.perf_counter() - t0) / 60.0)
    rem_min = elapsed_min * (1.0 / max(1e-9, pct) - 1.0) if pct > 0.0 else 0.0
    logger.info(
        "%s %.2f%% concluído (%d/%d); restante estimado %.2f min",
        task,
        100.0 * pct,
        completed,
        total,
        rem_min,
    )


def process_jobs_(jobs: Sequence[Dict[str, Any]]) -> List[Any]:
    """Executa a lista de tarefas sequencialmente em processo único para depuração determinística."""
    return [expand_call(job) for job in jobs]


def process_jobs(
    jobs: Sequence[Dict[str, Any]],
    task: Optional[str] = None,
    num_threads: int = 1,
    backend: str = "process",
    progress: bool = False,
) -> List[Any]:
    """
    Executa tarefas em paralelo preservando a ordem determinística de entrada.
    Para `num_threads=1`, delega a `process_jobs_` sem instanciar pools externos.
    """
    job_list = list(jobs)
    if not job_list:
        return []

    bk = str(backend).strip().lower()
    if bk not in ("process", "thread"):
        raise ValueError(f"backend inválido '{backend}'. Utilize 'process' ou 'thread'.")

    n_workers = resolve_num_threads(num_threads)
    if n_workers <= 1 or len(job_list) <= 1:
        return process_jobs_(job_list)

    task_label = task or getattr(job_list[0].get("func"), "__name__", "process_jobs")
    t0 = time.perf_counter()
    results: List[Any] = [None] * len(job_list)
    total = len(job_list)
    use_shared_pool = (bk == "thread") and not getattr(_THREAD_LOCAL, "in_shared_pool", False)

    if use_shared_pool:
        pool = _get_shared_thread_pool(min(n_workers, total))
        future_map = {
            pool.submit(_run_in_shared_pool, job): idx for idx, job in enumerate(job_list)
        }
        completed = 0
        for fut in as_completed(future_map):
            idx = future_map[fut]
            results[idx] = fut.result()
            completed += 1
            if progress:
                _log_progress(completed, total, t0, task_label)
    else:
        pool_cls = ThreadPoolExecutor if bk == "thread" else ProcessPoolExecutor
        pool_kwargs: Dict[str, Any] = {"max_workers": min(n_workers, total)}
        if bk == "process":
            pool_kwargs["initializer"] = _init_worker_process
        with pool_cls(**pool_kwargs) as pool:
            future_map = {
                pool.submit(expand_call, job): idx for idx, job in enumerate(job_list)
            }
            completed = 0
            for fut in as_completed(future_map):
                idx = future_map[fut]
                results[idx] = fut.result()
                completed += 1
                if progress:
                    _log_progress(completed, total, t0, task_label)

    return results


def process_jobs_redux(
    jobs: Sequence[Dict[str, Any]],
    redux: Callable[[Any, Any], Any],
    task: Optional[str] = None,
    num_threads: int = 1,
    backend: str = "process",
    progress: bool = False,
    initial: Any = None,
) -> Any:
    """
    Executa tarefas em paralelo reduzindo resultados incrementalmente à medida que concluem,
    evitando retenção simultânea de saídas volumosas em memória (AFML Snippet 20.11).
    """
    job_list = list(jobs)
    if not job_list:
        return initial

    bk = str(backend).strip().lower()
    if bk not in ("process", "thread"):
        raise ValueError(f"backend inválido '{backend}'. Utilize 'process' ou 'thread'.")

    n_workers = resolve_num_threads(num_threads)
    acc = initial
    if n_workers <= 1 or len(job_list) <= 1:
        for job in job_list:
            item = expand_call(job)
            acc = item if acc is None else redux(acc, item)
        return acc

    task_label = task or getattr(job_list[0].get("func"), "__name__", "process_jobs_redux")
    t0 = time.perf_counter()
    total = len(job_list)
    use_shared_pool = (bk == "thread") and not getattr(_THREAD_LOCAL, "in_shared_pool", False)

    if use_shared_pool:
        pool = _get_shared_thread_pool(min(n_workers, total))
        futures = [pool.submit(_run_in_shared_pool, job) for job in job_list]
        for completed, fut in enumerate(as_completed(futures), start=1):
            item = fut.result()
            acc = item if acc is None else redux(acc, item)
            if progress:
                _log_progress(completed, total, t0, task_label)
    else:
        pool_cls = ThreadPoolExecutor if bk == "thread" else ProcessPoolExecutor
        pool_kwargs: Dict[str, Any] = {"max_workers": min(n_workers, total)}
        if bk == "process":
            pool_kwargs["initializer"] = _init_worker_process
        with pool_cls(**pool_kwargs) as pool:
            futures = [pool.submit(expand_call, job) for job in job_list]
            for completed, fut in enumerate(as_completed(futures), start=1):
                item = fut.result()
                acc = item if acc is None else redux(acc, item)
                if progress:
                    _log_progress(completed, total, t0, task_label)

    return acc


def mp_pandas_obj(
    func: Callable[..., Any],
    pd_obj: Tuple[str, Any],
    num_threads: int = 1,
    mp_batches: int = 1,
    lin_mols: bool = True,
    upper_triangle: bool = False,
    backend: str = "process",
    redux: Optional[Callable[[Any, Any], Any]] = None,
    progress: bool = False,
    task: Optional[str] = None,
    **kargs: Any,
) -> Any:
    """
    Despacha `func` em paralelo sobre partículas de `pd_obj = (nome_arg, colecao)`,
    particionando átomos em `num_threads * mp_batches` moléculas (lineares ou aninhadas)
    e reagrupando o resultado em ordem determinística (AFML Snippet 20.7).

    Nota: para `backend="process"` (sobretudo no modo `spawn` do Windows), `func` deve ser
    uma função de nível de módulo serializável por pickle.
    """
    arg_name, atoms = pd_obj
    n_atoms = len(atoms)
    if n_atoms == 0:
        return [] if redux is None else None

    n_workers = resolve_num_threads(num_threads)
    n_batches = max(1, int(mp_batches))
    n_parts = n_workers * n_batches if n_workers > 1 else 1
    if lin_mols:
        parts = lin_parts(n_atoms, n_parts)
    else:
        parts = nested_parts(n_atoms, n_parts, upper_triangle=upper_triangle)

    jobs: List[Dict[str, Any]] = []
    for i in range(1, len(parts)):
        s_i, e_i = int(parts[i - 1]), int(parts[i])
        if e_i <= s_i:
            continue
        chunk = atoms.iloc[s_i:e_i] if isinstance(atoms, (pd.DataFrame, pd.Series)) else atoms[s_i:e_i]
        job = dict(kargs)
        job[arg_name] = chunk
        job["func"] = func
        jobs.append(job)

    task_name = task or getattr(func, "__name__", "mp_pandas_obj")
    if redux is not None:
        return process_jobs_redux(
            jobs,
            redux=redux,
            task=task_name,
            num_threads=n_workers,
            backend=backend,
            progress=progress,
        )

    out = process_jobs(
        jobs,
        task=task_name,
        num_threads=n_workers,
        backend=backend,
        progress=progress,
    )
    if not out:
        return out

    first = out[0]
    if isinstance(first, (pd.DataFrame, pd.Series)):
        return pd.concat(out, axis=0)
    if isinstance(first, np.ndarray):
        return np.concatenate(out, axis=0) if first.ndim >= 1 else np.asarray(out)
    if isinstance(first, dict):
        merged: Dict[Any, Any] = {}
        for part_dict in out:
            merged.update(part_dict)
        return merged
    if isinstance(first, list):
        flat: List[Any] = []
        for sub in out:
            flat.extend(sub)
        return flat
    return out
