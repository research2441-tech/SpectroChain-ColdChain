"""Discrete-time model of a Hyperledger Fabric (Raft) ordering pipeline.

This module reproduces the *scheduling logic* of the four configurations so
that they can be compared under identical workloads, seeds and failures. It
is not a live Fabric network: measured throughput and latency of a real
deployment must come from Hyperledger Caliper (see README). The Raft
protocol itself is never altered; configurations differ only in what the
client gateway submits first and in the batch parameters
(BatchTimeout / MaxMessageCount) that Fabric already exposes.

Configurations
--------------
A  Baseline Fabric               FIFO queue, fixed batch parameters
B  Network-only optimisation     FIFO queue, batch parameters chosen from the
                                 predicted congestion N
C  Spectral thermal-risk sched.  queue ordered by urgency U (Eq. 6), early
                                 block cut for urgent alerts, fixed batches
D  Integrated framework          queue ordered by priority P (Eq. 8), early
                                 cut, batch parameters chosen from N
"""

import numpy as np

from config import Config
from network_predictor import CongestionPredictor
from urgency_priority import priority

STEP = 0.010                    # simulation step (s)
BLOCK_OVERHEAD_S = 0.020        # per-block ordering/validation overhead
URGENT_QUANTILE = 0.75          # alerts in the top quarter of urgency are "urgent"


def _arrivals(cfg: Config, rng, alert_u_pool):
    lc = cfg.ledger
    n_steps = int(lc.duration_s / STEP)
    phase = rng.uniform(0, lc.burst_every_s)
    t = np.arange(n_steps) * STEP
    burst = ((t + phase) % lc.burst_every_s) < lc.burst_len_s
    mult = np.where(burst, lc.burst_factor, 1.0)
    n_r = rng.poisson(lc.routine_rate_tps * STEP * mult)
    n_a = rng.poisson(lc.alert_rate_tps * STEP * np.ones(n_steps))
    sub, is_alert = [], []
    for i in range(n_steps):
        k = n_r[i] + n_a[i]
        if k:
            sub.append(t[i] + rng.uniform(0, STEP, k))
            is_alert.append(np.r_[np.zeros(n_r[i], bool), np.ones(n_a[i], bool)])
    sub = np.concatenate(sub)
    is_alert = np.concatenate(is_alert)
    order = np.argsort(sub)
    sub, is_alert = sub[order], is_alert[order]
    u = np.zeros(sub.size)
    u[is_alert] = rng.choice(alert_u_pool, is_alert.sum())
    endorse = np.clip(rng.normal(*cfg.ledger.endorse_ms, sub.size), 2, None) / 1000.0
    return sub, sub + endorse, is_alert, u


def simulate(config_name: str, cfg: Config, alert_u_pool, seed: int,
             predictor: CongestionPredictor = None, fail_at: float = None,
             election_s: float = 2.0, record_windows: bool = False):
    lc = cfg.ledger
    rng = np.random.default_rng(seed)
    prioritised = config_name in ("C", "D")
    adaptive = config_name in ("B", "D")
    sub, ready, is_alert, u = _arrivals(cfg, rng, alert_u_pool)
    n0 = sub.size

    # dynamic arrays (retries are appended)
    cap = int(n0 * 4) + 10
    A_sub = np.empty(cap); A_ready = np.empty(cap); A_alert = np.zeros(cap, bool)
    A_u = np.zeros(cap); A_n = np.zeros(cap); A_origin = np.empty(cap, int)
    A_commit = np.full(cap, np.nan); A_detect = np.empty(cap)
    A_sub[:n0], A_ready[:n0], A_alert[:n0], A_u[:n0] = sub, ready, is_alert, u
    A_origin[:n0] = np.arange(n0); A_detect[:n0] = sub
    n_tx = n0
    retries = 0

    per_tx_s = 1.0 / lc.capacity_tps
    batch_timeout, max_batch = lc.batch_timeout_ms / 1000.0, lc.max_batch
    tx_timeout = lc.tx_timeout_ms / 1000.0
    pool = []                       # transaction ids waiting at the orderer
    next_idx = 0                    # next transaction (by ready time) to enter the pool
    pending_retry = []              # (ready_time, id)
    free_at = 0.0
    busy = 0.0
    congestion = 0.0
    win_arr, win_q, win_lat = [], [], []
    w_count, w_lat_sum, w_lat_n = 0, 0.0, 0
    peak_pool = 0
    fail_end = fail_at + election_s if fail_at is not None else None
    urgent_u = float(np.quantile(alert_u_pool, URGENT_QUANTILE))
    # early block cut for urgent alerts; in D the score is P = alpha*U + ..., so the
    # threshold is scaled by alpha to refer to the same urgency level
    tau = urgent_u * (cfg.priority.alpha if config_name == "D" else 1.0)

    n_steps = int(lc.duration_s / STEP)
    order_ready = np.argsort(A_ready[:n0], kind="stable")
    for step in range(n_steps):
        now = (step + 1) * STEP
        # admit transactions whose endorsement finished
        while next_idx < n0 and A_ready[order_ready[next_idx]] <= now:
            tid = order_ready[next_idx]
            A_n[tid] = congestion
            pool.append(tid); next_idx += 1; w_count += 1
        if pending_retry:
            keep = []
            for rt, tid in pending_retry:
                if rt <= now:
                    A_n[tid] = congestion; pool.append(tid); w_count += 1
                else:
                    keep.append((rt, tid))
            pending_retry = keep
        # client-side timeouts -> resubmission (every 100 ms)
        if step % 10 == 0 and pool:
            p_arr = np.array(pool)
            late = now - A_sub[p_arr] > tx_timeout
            if late.any():
                for tid in p_arr[late]:
                    if n_tx >= cap:
                        break
                    nid = n_tx; n_tx += 1; retries += 1
                    A_sub[nid] = now; A_ready[nid] = now + 0.05; A_alert[nid] = A_alert[tid]
                    A_u[nid] = A_u[tid]; A_origin[nid] = A_origin[tid]; A_detect[nid] = A_detect[tid]
                    pending_retry.append((A_ready[nid], nid))
                pool = p_arr[~late].tolist()
        peak_pool = max(peak_pool, len(pool))

        # adaptive batch parameters (B, D), refreshed once per second
        if step % 100 == 99:
            win_arr.append(w_count); win_q.append(len(pool))
            win_lat.append(w_lat_sum / w_lat_n if w_lat_n else 0.0)
            w_count, w_lat_sum, w_lat_n = 0, 0.0, 0
            if predictor is not None:
                congestion = predictor.congestion(win_arr, win_q, win_lat)
        # the controller combines the 1-s forecast with the queue it sees now
        if adaptive and step % 10 == 0:
            load = max(congestion, len(pool) / (0.25 * lc.capacity_tps))
            level = 0 if load < 0.2 else (1 if load < 0.6 else 2)
            batch_timeout = lc.adaptive_timeouts_ms[level] / 1000.0
            max_batch = lc.adaptive_batches[level]

        orderer_up = fail_at is None or not (fail_at <= now < fail_end)
        if not pool or now < free_at or not orderer_up:
            continue
        p_arr = np.array(pool)
        oldest = A_ready[p_arr].min()
        cut = len(pool) >= max_batch or now - oldest >= batch_timeout
        if prioritised:
            q = np.clip((now - A_sub[p_arr]) / tx_timeout, 0, 1)
            score = A_u[p_arr] if config_name == "C" else priority(A_u[p_arr], A_n[p_arr], q, cfg)
            cut = cut or bool((A_alert[p_arr] & (score >= tau)).any())
        if not cut:
            continue
        if prioritised:
            k = min(max_batch, len(pool))
            sel = np.lexsort((A_ready[p_arr], -score))[:k]
        else:
            sel = np.arange(min(max_batch, len(pool)))
        block = p_arr[sel]
        service = BLOCK_OVERHEAD_S + block.size * per_tx_s
        free_at = now + service
        busy += service
        commit = free_at + np.clip(rng.normal(*lc.commit_ms, block.size), 5, None) / 1000.0
        A_commit[block] = commit
        lat = commit - A_sub[block]
        w_lat_sum += lat.sum(); w_lat_n += lat.size
        mask = np.ones(len(pool), bool); mask[sel] = False
        pool = p_arr[mask].tolist()

    return _metrics(config_name, cfg, n0, n_tx, retries, A_sub, A_commit, A_alert, A_u, A_origin,
                    A_detect, busy, peak_pool, fail_at, election_s, urgent_u,
                    (win_arr, win_q, win_lat) if record_windows else None)


def _metrics(name, cfg, n0, n_tx, retries, A_sub, A_commit, A_alert, A_u, A_origin, A_detect,
             busy, peak_pool, fail_at, election_s, urgent_u, windows):
    lc = cfg.ledger
    ids = np.arange(n_tx)
    done = ~np.isnan(A_commit[ids]) & (A_commit[ids] <= lc.duration_s)
    committed = ids[done]
    origins = np.unique(A_origin[committed])
    lat = A_commit[committed] - A_sub[committed]
    alert = committed[A_alert[committed]]
    urgent = alert[A_u[alert] >= urgent_u]
    first_try = committed[committed < n0]
    # availability and recovery from 1-s windows of commit latency
    t_commit = A_commit[committed]
    edges = np.arange(0, lc.duration_s + 1)
    cnt, _ = np.histogram(t_commit, edges)
    lat_sum, _ = np.histogram(t_commit, edges, weights=lat)
    mean_lat = np.divide(lat_sum, cnt, out=np.full(cnt.size, np.inf), where=cnt > 0)
    available = (cnt > 0) & (mean_lat < lc.tx_timeout_ms / 2000.0)
    recovery = np.nan
    if fail_at is not None:
        pre = mean_lat[int(fail_at) - 10:int(fail_at)]
        ref = np.median(pre[np.isfinite(pre)]) if np.isfinite(pre).any() else 0.1
        after = np.arange(int(fail_at), mean_lat.size)
        ok = after[(mean_lat[after] <= 1.2 * ref + 0.05) & (after >= fail_at + election_s)]
        recovery = float(ok[0] + 1 - fail_at) if ok.size else float(lc.duration_s - fail_at)
    return {
        "config": name,
        "throughput_tps": origins.size / lc.duration_s,                         # Eq. (11)
        "latency_ms": 1000 * float(lat.mean()),
        "latency_p95_ms": 1000 * float(np.percentile(lat, 95)),
        "alert_delay_ms": 1000 * float((A_commit[alert] - A_detect[alert]).mean()),   # Eq. (12)
        "urgent_alert_delay_ms": 1000 * float((A_commit[urgent] - A_detect[urgent]).mean()) if urgent.size else np.nan,
        "success_rate_pct": 100.0 * first_try.size / n0,
        "resubmission_overhead_pct": 100.0 * retries / n0,
        "orderer_busy_pct": 100.0 * busy / lc.duration_s,
        "peak_queue": peak_pool,
        "availability_pct": 100.0 * available.mean(),
        "recovery_s": recovery,
        "windows": windows,
    }


def train_predictor(cfg: Config, alert_u_pool, seed: int = 999) -> CongestionPredictor:
    """Fit the congestion model on a separate warm-up run of configuration A.

    The warm-up run uses its own seed, so none of the evaluation runs is seen
    during fitting.
    """
    probe = simulate("A", cfg, alert_u_pool, seed, predictor=None, record_windows=True)
    arrivals, queue, latency = probe["windows"]
    pred = CongestionPredictor(capacity_tps=cfg.ledger.capacity_tps)
    return pred.fit(arrivals, queue, latency)
