"""Configuration loader merging base settings with conference/journal track overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_config(
    track: str = "conference",
    config_dir: str | Path | None = None,
    root_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Load and merge base.yaml with track-specific YAML (conference or journal)."""
    if track not in {"conference", "journal"}:
        raise ValueError(f"Unknown track '{track}'. Expected 'conference' or 'journal'.")

    project_root = Path(root_dir) if root_dir else Path(__file__).resolve().parents[1]
    cfg_root = Path(config_dir) if config_dir else project_root / "configs"

    with open(cfg_root / "base.yaml", "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(cfg_root / f"{track}.yaml", "r", encoding="utf-8") as f:
        track_cfg = yaml.safe_load(f)

    merged = _deep_merge(base_cfg, track_cfg)
    merged["project"]["root_dir"] = str(project_root)

    # Resolve key paths cleanly relative to project_root
    merged["paths"] = {
        "raw_dir": str(project_root / merged["data"]["raw_dir"]),
        "processed_dir": str(project_root / merged["data"]["processed_dir"]),
        "output_dir": str(project_root / merged["project"]["output_dir"] / track),
        "checkpoints_dir": str(project_root / merged["project"]["output_dir"] / "checkpoints"),
        "figures_dir": str(project_root / merged["project"]["output_dir"] / track / "figures"),
        "tables_dir": str(project_root / merged["project"]["output_dir"] / track / "tables"),
        "logs_dir": str(project_root / merged["project"]["output_dir"] / track / "logs"),
    }
    for p in merged["paths"].values():
        Path(p).mkdir(parents=True, exist_ok=True)
    return merged
