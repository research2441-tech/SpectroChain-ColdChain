# SpectroChain-ColdChain

Reference implementation for the article **"Spectroscopy-Driven Intelligent Optical Sensing and Machine Learning-Based Adaptive Blockchain Optimization for Pharmaceutical Cold-Chain Monitoring"** (Aswini D and Suganthi N, submitted to *Scientific Reports*).

The repository covers the whole processing chain described in the article:

1. fluorescence calibration of the fibre-optic probe (Eq. 1);
2. spectral preprocessing, i.e. background subtraction, smoothing and SNV (Eqs. 2–3);
3. spectral and temporal feature extraction, including the integrated spectral area (Eq. 4);
4. normal / warning / critical classification with Decision Tree, SVM, Gradient Boosting and Random Forest (softmax, Eq. 5);
5. thermal-event urgency and transaction priority (Eqs. 6–9);
6. congestion prediction and adaptive transaction scheduling for the four configurations A–D;
7. Hyperledger Fabric chaincode for shipment registration, compliance checking, alerts, corrective actions and the SHA-256 hash chain (Eq. 10);
8. throughput and alert-recording delay (Eqs. 11–12), and statistical testing over repeated runs.

Equation numbers follow the revised manuscript.

## Scope of the default run

* **Spectra are synthetic.** `spectral_simulator.py` generates fluorescence spectra from the Eq. (1) intensity model, a linear peak shift, probe gain variation, a sloping background and detector noise. It covers five shipment scenarios: normal storage, gradual rise, short excursion, prolonged excursion and sudden change. Measured spectra can be used instead; see *Using measured data* below.
* **The ledger comparison is a discrete-time model, not a live Fabric network.** `ledger_simulator.py` models endorsement, the ordering queue, block cutting (`BatchTimeout`, `MaxMessageCount`), commit and client time-outs. All four configurations see identical workloads, seeds and orderer failures. The Raft protocol is never modified; the configurations differ only in the order in which the gateway submits transactions and in the batch parameters Fabric already exposes. For measured throughput and latency, deploy `coldchain_chaincode.go` on a Fabric network and drive it with Hyperledger Caliper.
* Because of these two points, the numbers produced here illustrate the method and **will not equal the values reported in the article**. The original records are available from the corresponding author (see the article's Data availability statement).

## Files

| File | Purpose |
|---|---|
| `config.py` | All parameters (sensor model, thermal limits, dataset size, weights, ledger model) |
| `spectral_simulator.py` | Synthetic spectra, temperature traces, ground-truth labels |
| `preprocessing.py` | Alignment, background subtraction (Eq. 2), Savitzky–Golay smoothing, SNV (Eq. 3) |
| `features.py` | Peak intensity, peak position, FWHM, Eq. (4) area, band ratio, estimated temperature, temporal features |
| `calibration.py` | Fit and inversion of Eq. (1) plus peak shift, combined by inverse-variance weighting |
| `thermal_classifier.py` | Shipment-level split, hyper-parameter search, four classifiers, metrics, softmax (Eq. 5) |
| `urgency_priority.py` | Urgency U (Eq. 6), weight checks (Eqs. 7, 9), priority P (Eq. 8) |
| `network_predictor.py` | Ridge-regression forecast of next-second queue length, normalised congestion N |
| `ledger_simulator.py` | Configurations A–D, orderer failure, metrics (Eqs. 11–12) |
| `hash_chain.py` | Off-chain mirror of the chaincode hash chain (Eq. 10) |
| `statistics_analysis.py` | Mean, SD, 95 % CI, ANOVA or Kruskal–Wallis, Holm-corrected pairwise tests, effect sizes |
| `run_all.py` | Runs everything and writes tables, figures and raw records |
| `smoke_test.py` | Quick self-checks of every equation and module |
| `coldchain_chaincode.go`, `go.mod` | Hyperledger Fabric chaincode (Go, fabric-contract-api-go v2) |

## Installation

Python 3.10 or newer:

```bash
pip install -r requirements.txt
python smoke_test.py          # about 2 s
python run_all.py             # full run, about 2 min on a laptop
python run_all.py --quick     # smaller dataset and 3 ledger runs
python run_all.py --runs 10   # choose the number of ledger runs per configuration
```

Results are written to `outputs/`:

| Output | Content |
|---|---|
| `table_calibration.csv`, `calibration_raw.csv`, `fig_calibration.png` | Calibration at 2–15 °C, 10 repeats per set-point |
| `spectral_features.csv`, `class_balance.csv` | Feature matrix with labels, true temperature and scenario |
| `table_classification.csv`, `confusion_*.csv`, `fig_classification.png` | Classifier comparison on held-out shipments |
| `alert_urgency_samples.csv` | Urgency values of predicted alerts; these feed the ledger model |
| `ledger_runs_raw.csv` | Every run of every configuration |
| `table_ledger_summary.csv` | Mean, SD and 95 % CI per metric |
| `ledger_omnibus_tests.csv`, `ledger_pairwise_tests.csv` | Significance tests and effect sizes |
| `ledger_saturation_raw.csv` | Maximum sustainable throughput under overload |
| `fig_ledger.png` | Ledger comparison figure |
| `hash_chain_check.json` | Chain verification and tamper test |
| `numbers.json` | All headline numbers |
| `run_manifest.json` | Library versions, seeds and run time |

## Method details worth knowing

* **Magnitude and shape features.** SNV (Eq. 3) removes absolute intensity, but absolute intensity is where Eq. (1) keeps its temperature information. Peak intensity and the absolute area are therefore taken from the background-corrected spectrum S_c, while the normalised area is computed on S_n.
* **Leakage control.** Train, validation and test sets are split by shipment, and every scenario appears in each part. Hyper-parameters are tuned on the validation shipments only.
* **Labels.** A reading is a *warning* when it lies outside 2–8 °C but within a 2 °C margin for at most 30 min. It is *critical* beyond the margin or after more than 30 min out of range.
* **Urgency (Eq. 6).** R_i is the expected severity from the class probabilities (normal 0, warning 0.5, critical 1). D_i is the time out of range divided by 120 min. M_i is the largest deviation over the last 30 min divided by 10 °C.
* **Priority (Eq. 8).** N_i is the congestion forecast when transaction i is submitted. Q_i is its waiting time divided by the client time-out, so a routine update gains priority while it waits and cannot starve behind alerts.
* **Adaptive batching (B, D).** The controller combines the one-second forecast with the current queue length and switches between three (BatchTimeout, MaxMessageCount) pairs.
* **Urgent alerts** are the top quarter of urgency values. These alerts also trigger an early block cut in configurations C and D.
* **Metric proxies.** `orderer_busy_pct` is the share of time the modelled ordering service is occupied; it stands in for CPU load on a live node. `resubmission_overhead_pct` counts the extra traffic caused by client time-outs. Neither replaces resource measurements on a real deployment.
* **Effect sizes.** `ledger_pairwise_tests.csv` compares D with A, B and C. Cohen's d is (mean of D − mean of the other), so a negative d means D is lower. The rank-biserial r is positive when D tends to have the lower values. Lower is better for latency, delay, overhead and recovery time, and higher is better for throughput, success rate and availability.

## Using measured data

Replace the call to `generate_dataset(cfg)` in `run_all.py` with a loader that returns the same dictionary:

```python
{
  "wavelength": (n_pixels,),          # nm
  "spectra": (n_readings, n_pixels),  # raw counts or a.u.
  "temperature": (n_readings,),       # reference thermometer, deg C
  "label": (n_readings,),             # 0 normal, 1 warning, 2 critical
  "shipment": (n_readings,),          # shipment id
  "minute": (n_readings,),            # time since start of shipment
  "scenario": (n_readings,),          # any grouping used for stratified splits
}
```

For calibration, pass the measured set-point spectra to `step_calibration` in the same way. Spectra recorded on a different wavelength axis can be resampled with `preprocessing.align_to_grid`.

## Deploying the chaincode

```bash
go mod tidy                       # resolves and verifies fabric-contract-api-go
go build ./...
# with the Fabric test network (fabric-samples/test-network):
./network.sh up createChannel -c coldchain
./network.sh deployCC -c coldchain -ccn coldchain -ccp /path/to/SpectroChain-ColdChain -ccl go
```

Example invocations:

```bash
peer chaincode invoke ... -c '{"function":"RegisterShipment","Args":["SHP-001","Vaccine-X","2","8"]}'
peer chaincode invoke ... -c '{"function":"RecordObservation","Args":["SHP-001","probe-1","2026-12-17T10:00:00Z","9.46","523.0","warning","0.41"]}'
peer chaincode query  ... -c '{"function":"VerifyChain","Args":["SHP-001"]}'
```

`RecordObservation` emits a `ThermalAlert` event for warning, critical or non-compliant readings. `hash_chain.observation_record` builds exactly the same canonical record, so ledger exports can be checked off-chain. A test hash computed in Go and in Python is identical.

The chaincode was checked with `gofmt` and type-checked against a local stand-in for the contract API. It has not been built against the published `fabric-contract-api-go` module in this environment, so run `go mod tidy && go build` before deployment.

## Licence and citation

MIT licence (see `LICENSE`). When using this code, please cite the article; citation metadata are in `CITATION.cff`.
