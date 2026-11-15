from pathlib import Path

import yaml  # pyright: ignore[reportMissingModuleSource]

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None) -> dict:
    p = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def resolve(cfg: dict, key: str) -> Path:
    """Return absolute path for data.paths.<key>, creating it if missing."""
    p = ROOT / cfg["data"]["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def reports_dir(sub: str = "tables") -> Path:
    p = ROOT / "reports" / sub
    p.mkdir(parents=True, exist_ok=True)
    return p
