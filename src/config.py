from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

for directory in (RAW, PROC, MODELS, REPORTS):
    directory.mkdir(parents=True, exist_ok=True)

H3_RES = 8
MIN_TRAIN_INCIDENTS = 5
LEVEL_NAMES = ["Low", "Medium", "High"]
RISK_WEIGHTS = (1, 2, 3)
MULTIPLIERS = {0: 1.00, 1: 1.25, 2: 1.50}
RANDOM_STATE = 42

OSM_PLACE_FEATURES = ("n_school", "n_hospital", "n_bar", "n_industrial")
STATIC_FEATURES = ("pop_density", *OSM_PLACE_FEATURES, "road_km", "industrial_hops")
OBSERVED_CONTEXT = ("lag_1w", "lag_4w", "lag_12w", "mean_4w")
