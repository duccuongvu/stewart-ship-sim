from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
STEWART_DIR = ROOT / "third_party" / "stewart_platform_mujoco"
STEWART_XML = STEWART_DIR / "stewart_platform.xml"


def results_dir() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR
