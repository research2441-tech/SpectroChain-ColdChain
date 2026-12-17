"""Run the complete SpectroChain pipeline and write every table, figure and
raw run record to the output folder.

    python run_all.py                 # full run (30 ledger runs per configuration)
    python run_all.py --runs 5        # fewer ledger runs
    python run_all.py --quick         # small dataset, 3 runs; for a quick check
"""

import argparse
import json
import os
import platform
import time
import tracemalloc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from calibration import OpticalCalibration, estimation_error_percent
from config import CLASS_NAMES, CONFIG_NAMES, Config
from features import FEATURE_COLUMNS, add_temporal_features, peak_position, spectral_features
from hash_chain import HashChain, observation_record
from ledger_simulator import simulate, train_predictor
from preprocessing import preprocess
from spectral_simulator import calibration_sweep, generate_dataset, intensity_model
from statistics_analysis import summarise, test_metric
from thermal_classifier import class_probabilities, compare_models, confusion_frame
from urgency_priority import check_weights, urgency

LEDGER_METRICS = ["throughput_tps", "latency_ms", "latency_p95_ms", "alert_delay_ms",
                  "urgent_alert_delay_ms", "success_rate_pct", "resubmission_overhead_pct",
                  "orderer_busy_pct", "peak_queue", "availability_pct", "recovery_s"]


def step_calibration(cfg, out):
    wl, rows = calibration_sweep(cfg)
    temps = np.array([r[0] for r in rows], float)
    spectra = np.vstack([r[2] for r in rows])
    s_c, _ = preprocess(wl, spectra)
    max_i, peaks = s_c.max(axis=1), peak_position(wl, s_c)
    cal = OpticalCalibration(t0=cfg.sensor.t0).fit(temps, max_i, peaks)
    est = cal.predict(max_i, peaks)
    span = temps.max() - temps.min()
    df = pd.DataFrame({"temperature_C": temps, "measured_intensity": max_i, "peak_nm": peaks,
                       "estimated_C": est, "abs_error_C": np.abs(est - temps),
                       "error_pct_of_span": estimation_error_percent(temps, est, span)})
    df.to_csv(os.path.join(out, "calibration_raw.csv"), index=False)
    table = df.groupby("temperature_C").agg(
        measured_intensity=("measured_intensity", "mean"), peak_nm=("peak_nm", "mean"),
        abs_error_C=("abs_error_C", "mean"), error_pct_of_span=("error_pct_of_span", "mean")).reset_index()
    table.insert(1, "model_intensity_eq1", intensity_model(table["temperature_C"], cfg))
    table.to_csv(os.path.join(out, "table_calibration.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(table["temperature_C"], table["model_intensity_eq1"], "k-", label="Eq. (1) model")
    ax.errorbar(table["temperature_C"], table["measured_intensity"],
                yerr=df.groupby("temperature_C")["measured_intensity"].std(), fmt="o", color="k",
                mfc="white", capsize=3, label="Measured (mean ± SD)")
    ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Peak intensity (a.u.)")
    ax.legend(frameon=False); ax.grid(ls=":", color="#bbb"); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_calibration.png"), dpi=300); plt.close(fig)
    return cal, table


def step_classification(cfg, cal, out):
    data = generate_dataset(cfg)
    t0 = time.perf_counter()
    tracemalloc.start()
    s_c, s_n = preprocess(data["wavelength"], data["spectra"])
    feats = spectral_features(data["wavelength"], s_c, s_n, cfg, cal)
    feats = add_temporal_features(feats, data["shipment"], data["minute"], cfg)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    prep_ms = 1000 * (time.perf_counter() - t0) / len(feats)
    X, y, g = feats[FEATURE_COLUMNS], data["label"], data["shipment"]
    pd.DataFrame({"label": [CLASS_NAMES[i] for i in y]}).value_counts().to_csv(
        os.path.join(out, "class_balance.csv"))
    feats.assign(label=y, temperature_C=data["temperature"], scenario=data["scenario"]).to_csv(
        os.path.join(out, "spectral_features.csv"), index=False)

    table, models, cms, split = compare_models(X, y, g, data["scenario"], cfg)
    table.to_csv(os.path.join(out, "table_classification.csv"), index=False)
    for name, cm in cms.items():
        confusion_frame(cm).to_csv(os.path.join(out, f"confusion_{name.replace(' ', '_').lower()}.csv"))

    rf = models["Random Forest"]
    test_mask = np.isin(g, split["test_shipments"])
    Xt = X[test_mask]
    t1 = time.perf_counter()
    proba = class_probabilities(rf, Xt)
    infer_ms = 1000 * (time.perf_counter() - t1) / len(Xt)
    pred = proba.argmax(axis=1)
    u = urgency(proba, Xt["minutes_out"], Xt["max_dev_window"], cfg)
    alerts = u[pred > 0]
    pd.DataFrame({"urgency": alerts}).to_csv(os.path.join(out, "alert_urgency_samples.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.2
    for j, (m, hatch) in enumerate(zip(["accuracy", "precision", "recall", "f1"], ["//", "xx", "..", "\\\\"])):
        ax.bar(np.arange(len(table)) + (j - 1.5) * w, table[m], w, fill=False, hatch=hatch,
               edgecolor="k", label=m.capitalize() if m != "f1" else "F1-score")
    ax.set_xticks(np.arange(len(table))); ax.set_xticklabels(table["model"])
    ax.set_ylim(max(0, table[["accuracy", "precision", "recall", "f1"]].values.min() - 10), 100)
    ax.set_ylabel("Score (%)"); ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.grid(axis="y", ls=":", color="#bbb"); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_classification.png"), dpi=300); plt.close(fig)

    timing = {"preprocess_and_features_ms_per_reading": prep_ms,
              "rf_inference_ms_per_reading": infer_ms,
              "feature_pipeline_peak_memory_MB": peak_mem / 2 ** 20,
              "split": {k: v for k, v in split.items() if k != "test_shipments"},
              "test_shipments": split["test_shipments"]}
    return table, alerts, timing, (Xt, pred, u, feats.loc[test_mask, ["shipment", "minute"]])


def step_ledger(cfg, alert_pool, out, n_runs):
    check_weights(cfg)
    predictor = train_predictor(cfg, alert_pool, seed=cfg.ledger.seed + 10_000)
    rows = []
    for run in range(n_runs):
        seed = cfg.ledger.seed + run          # same workload and failure for all four
        for c in "ABCD":
            r = simulate(c, cfg, alert_pool, seed, predictor=predictor, fail_at=cfg.ledger.duration_s / 2)
            r.pop("windows"); r["run"] = run
            rows.append(r)
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out, "ledger_runs_raw.csv"), index=False)
    summary = summarise(runs, LEDGER_METRICS)
    summary.to_csv(os.path.join(out, "table_ledger_summary.csv"), index=False)
    omni, pairs = [], []
    for m in LEDGER_METRICS:
        o, p = test_metric(runs, m)
        omni.append(o); pairs.append(p)
    pd.DataFrame(omni).to_csv(os.path.join(out, "ledger_omnibus_tests.csv"), index=False)
    pd.concat(pairs).to_csv(os.path.join(out, "ledger_pairwise_tests.csv"), index=False)

    # saturation test: offered load above capacity, no failure
    sat_cfg = Config(**{**cfg.__dict__})
    sat_cfg.ledger = type(cfg.ledger)(**{**cfg.ledger.__dict__, "routine_rate_tps": 900.0, "burst_factor": 1.0})
    sat = []
    for run in range(max(3, n_runs // 3)):
        for c in "ABCD":
            r = simulate(c, sat_cfg, alert_pool, 50_000 + run, predictor=predictor)
            r.pop("windows"); r["run"] = run; sat.append(r)
    sat = pd.DataFrame(sat)
    sat.to_csv(os.path.join(out, "ledger_saturation_raw.csv"), index=False)

    means = runs.groupby("config")[LEDGER_METRICS].mean()
    sds = runs.groupby("config")[LEDGER_METRICS].std()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, m, lab in zip(axes, ["throughput_tps", "latency_ms", "alert_delay_ms"],
                          ["Throughput (TPS)", "Confirmation latency (ms)", "Alert-recording delay (ms)"]):
        ax.bar(means.index, means[m], yerr=sds[m], fill=False, hatch="//", edgecolor="k", capsize=3)
        ax.set_title(lab, fontsize=10); ax.grid(axis="y", ls=":", color="#bbb")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_ledger.png"), dpi=300); plt.close(fig)
    return summary, sat, predictor


def step_hash_chain(sample, cfg, out):
    """Chain every alert reading of the test shipments as the chaincode would."""
    Xt, pred, u, meta = sample
    chains = {}
    for i in np.where(pred > 0)[0]:
        sid = f"SHP-{int(meta['shipment'].iloc[i]):03d}"
        ch = chains.setdefault(sid, HashChain())
        temp = float(Xt["est_temp"].iloc[i])
        rec = observation_record(sid, len(ch.records) + 1, "probe-1", f"t+{meta['minute'].iloc[i]:.0f}min",
                                 temp, float(Xt["peak_wavelength"].iloc[i]), CLASS_NAMES[int(pred[i])],
                                 float(u[i]), cfg.thermal.allowed_low_c <= temp <= cfg.thermal.allowed_high_c
                                 and pred[i] != 2)
        ch.append(rec)
    n_rec = sum(len(c.records) for c in chains.values())
    all_ok = all(c.verify()[0] for c in chains.values())
    tamper = None
    if chains:
        sid, ch = max(chains.items(), key=lambda kv: len(kv[1].records))
        k = len(ch.records) // 2
        ch.records[k]["estTempC"] = f"{float(ch.records[k]['estTempC']) - 3.0:.3f}"
        ok, where = ch.verify()
        tamper = {"shipment": sid, "modified_record": k, "detected": (not ok) and where == k}
    res = {"shipments": len(chains), "records": n_rec, "all_chains_valid": all_ok, "tamper_test": tamper}
    with open(os.path.join(out, "hash_chain_check.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = Config()
    if a.quick:
        cfg.data.n_shipments, cfg.ledger.duration_s = 20, 60.0
    n_runs = a.runs or (3 if a.quick else cfg.ledger.n_runs)
    out = a.out or cfg.out_dir
    os.makedirs(out, exist_ok=True)
    t_start = time.time()

    cal, cal_table = step_calibration(cfg, out)
    cls_table, alerts, timing, sample = step_classification(cfg, cal, out)
    ledger_summary, sat, predictor = step_ledger(cfg, alerts, out, n_runs)
    chain = step_hash_chain(sample, cfg, out)

    piv = ledger_summary.pivot(index="config", columns="metric", values="mean")
    e2e = timing["preprocess_and_features_ms_per_reading"] + timing["rf_inference_ms_per_reading"]
    numbers = {
        "calibration": cal.summary(),
        "classification": cls_table.drop(columns="best_params").set_index("model").round(2).to_dict("index"),
        "ledger_mean_over_runs": {CONFIG_NAMES[c]: piv.loc[c].round(2).to_dict() for c in piv.index},
        "end_to_end_response_ms": {CONFIG_NAMES[c]: round(e2e + piv.loc[c, "alert_delay_ms"], 1) for c in piv.index},
        "saturation_throughput_tps": sat.groupby("config")["throughput_tps"].mean().round(1).to_dict(),
        "predictor_train_mae_tx": round(predictor.train_mae, 2),
        "timing": timing,
        "hash_chain": chain,
        "n_ledger_runs_per_config": n_runs,
    }
    with open(os.path.join(out, "numbers.json"), "w") as f:
        json.dump(numbers, f, indent=2, default=float)
    manifest = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                "seed_data": cfg.data.seed, "seed_ledger": cfg.ledger.seed,
                "runtime_s": round(time.time() - t_start, 1)}
    with open(os.path.join(out, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(cal_table.round(3).to_string(index=False))
    print(cls_table.drop(columns="best_params").round(2).to_string(index=False))
    print(piv[["throughput_tps", "latency_ms", "alert_delay_ms", "orderer_busy_pct",
               "availability_pct", "recovery_s"]].round(2).to_string())
    print("saturation throughput:", numbers["saturation_throughput_tps"])
    print("hash chain:", chain)
    print(f"done in {manifest['runtime_s']} s -> {out}/")


if __name__ == "__main__":
    main()
