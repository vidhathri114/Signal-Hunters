"""Configuration, constants, and deterministic seeds for Signal Hunters."""

from pathlib import Path

SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"

LABELS = [
    "eti_candidate",
    "rfi_persistent",
    "rfi_intermittent",
    "satellite_pass",
    "pulsar",
    "frb",
    "radar_chirp",
    "scintillating_star",
    "noise",
]

LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}
IDX_TO_LABEL = {i: label for i, label in enumerate(LABELS)}

# Priority hierarchy when multiple signals co-occur in a single cadence.
PRIORITY_ORDER = [
    "eti_candidate",
    "frb",
    "pulsar",
    "scintillating_star",
    "satellite_pass",
    "radar_chirp",
    "rfi_intermittent",
    "rfi_persistent",
    "noise",
]

N_FOLDS = 5
P2_ETI_RATE_GUARD = 0.10

# Physical telescope sampling parameters (from PROBLEM_STATEMENT.md)
TELESCOPE_PARAMS = {
    "GBT": {"channel_width_hz": 2.79, "tsamp_s": 18.25},
    "PKS": {"channel_width_hz": 3.81, "tsamp_s": 16.0},
}
