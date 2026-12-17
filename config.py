"""Central configuration for the SpectroChain cold-chain pipeline.

Every tunable value used by the other modules lives here, so a run can be
reproduced from this file plus the random seed. Equation numbers refer to
the revised manuscript (Eqs. 1-12).
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class SensorConfig:
    # Eq. (1): I(T) = I0 * exp(-k (T - T0))
    i0: float = 1.0205              # reference fluorescence intensity (a.u.) at T0
    t0: float = 0.0                 # reference temperature (deg C)
    k: float = 0.0192               # temperature-response coefficient (1/deg C)
    peak_nm_at_t0: float = 519.68   # emission peak at T0 (nm)
    peak_shift_nm_per_c: float = 0.3615  # red shift of the emission peak (nm/deg C)
    fwhm_nm: float = 38.0           # emission band width (nm)
    wl_min_nm: float = 470.0        # spectrometer range
    wl_max_nm: float = 580.0
    n_pixels: int = 441             # 0.25 nm sampling
    integ_lo_nm: float = 490.0      # lambda_1 in Eq. (4)
    integ_hi_nm: float = 560.0      # lambda_2 in Eq. (4)
    noise_sd: float = 0.006         # additive detector noise (a.u.)
    baseline_max: float = 0.04      # maximum sloping background (a.u.)
    gain_sd: float = 0.01           # probe-to-probe coupling gain variation


@dataclass
class ThermalConfig:
    # Product-specific storage window for a 2-8 deg C medicine
    allowed_low_c: float = 2.0
    allowed_high_c: float = 8.0
    warning_margin_c: float = 2.0     # 8-10 deg C (or 0-2 deg C) is a warning
    critical_minutes: float = 30.0    # excursion lasting longer than this is critical
    max_magnitude_c: float = 10.0     # used to normalise M_i in Eq. (6)
    max_duration_min: float = 120.0   # used to normalise D_i in Eq. (6)


@dataclass
class DatasetConfig:
    n_shipments: int = 60
    readings_per_shipment: int = 120  # one spectrum every 2 min for 4 h
    test_fraction: float = 0.2        # held out at shipment level
    val_fraction: float = 0.1
    seed: int = 42


@dataclass
class PriorityConfig:
    # Eq. (6) urgency weights, constrained by Eq. (7): w1 + w2 + w3 = 1
    w: Tuple[float, float, float] = (0.5, 0.2, 0.3)
    # Eq. (8) priority weights, constrained by Eq. (9): alpha + beta + gamma = 1
    alpha: float = 0.6
    beta: float = 0.25
    gamma: float = 0.15


@dataclass
class LedgerConfig:
    # Discrete-event model of a Fabric ordering pipeline (not a live network)
    duration_s: float = 120.0
    routine_rate_tps: float = 420.0     # offered routine updates per second
    alert_rate_tps: float = 20.0        # offered thermal alerts per second
    burst_factor: float = 1.8           # congestion bursts multiply the offered load
    burst_every_s: float = 20.0
    burst_len_s: float = 5.0
    endorse_ms: Tuple[float, float] = (18.0, 6.0)   # mean, sd of endorsement time
    commit_ms: Tuple[float, float] = (35.0, 10.0)   # validation + commit time
    capacity_tps: float = 800.0          # per-transaction validation rate (tx/s)
    batch_timeout_ms: float = 250.0      # Fabric BatchTimeout (default 2 s, tuned)
    max_batch: int = 200                 # Fabric MaxMessageCount
    adaptive_timeouts_ms: Tuple[float, ...] = (50.0, 100.0, 250.0)
    adaptive_batches: Tuple[int, ...] = (50, 100, 200)
    tx_timeout_ms: float = 3000.0        # client gives up and resubmits after this
    n_runs: int = 30                     # independent runs per configuration
    seed: int = 7


@dataclass
class Config:
    sensor: SensorConfig = field(default_factory=SensorConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    data: DatasetConfig = field(default_factory=DatasetConfig)
    priority: PriorityConfig = field(default_factory=PriorityConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    out_dir: str = "outputs"


CLASS_NAMES: Dict[int, str] = {0: "normal", 1: "warning", 2: "critical"}
CONFIG_NAMES: Dict[str, str] = {
    "A": "Baseline Fabric",
    "B": "Network-only optimization",
    "C": "Spectral thermal-risk scheduling",
    "D": "Integrated framework",
}
