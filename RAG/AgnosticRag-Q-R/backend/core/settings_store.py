from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

from dotenv import load_dotenv
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from default_config import SETTINGS_FILE_NAME, default_settings


APP_TITLE = "AgnosticRag-Q"

def settings_path(project_root: Path) -> Path:
    return project_root / SETTINGS_FILE_NAME


def load_settings(project_root: Path) -> Dict[str, Any]:
    path = settings_path(project_root)
    d = default_settings()

    if not path.exists():
        try:
            path.write_text(json.dumps(d, indent=2), encoding="utf-8")
        except Exception:
            pass
        return d

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return d
    except Exception:
        # corrupted -> rewrite defaults
        try:
            path.write_text(json.dumps(d, indent=2), encoding="utf-8")
        except Exception:
            pass
        return d

    merged = dict(d)
    merged.update(data)
    return merged


def save_settings(project_root: Path, new_settings: Dict[str, Any]) -> Dict[str, Any]:
    d = default_settings()
    merged = dict(d)
    merged.update(new_settings)
    settings_path(project_root).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def reset_settings(project_root: Path) -> Dict[str, Any]:
    d = default_settings()
    settings_path(project_root).write_text(json.dumps(d, indent=2), encoding="utf-8")
    return d


def load_env_from_settings(project_root: Path, s: Dict[str, Any]) -> None:
    env_path = (s.get("env_path") or "").strip()
    if not env_path:
        return

    p = Path(env_path)
    if not p.is_absolute():
        p = (project_root / p).resolve()

    if p.exists():
        load_dotenv(p, override=True)
        import os as _os
        loaded_key = _os.getenv("OPENAI_API_KEY", "")
        print(f"[ENV] Loaded {p} — OPENAI_API_KEY {'SET (len={})'.format(len(loaded_key)) if loaded_key else 'MISSING'}", flush=True)
    else:
        print(f"[ENV] keys file not found: {p}", flush=True)
