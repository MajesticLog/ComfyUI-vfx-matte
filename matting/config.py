"""Chemins locaux du projet, lus dans `config.local.toml` à la racine (non versionné).

Copier `config.example.toml` en `config.local.toml` et adapter les chemins à la machine.
"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_FILE = ROOT / "config.local.toml"
if not _FILE.exists():
    raise SystemExit(f"{_FILE.name} introuvable : copier config.example.toml en config.local.toml et l'adapter.")
_cfg = tomllib.loads(_FILE.read_text(encoding="utf-8"))

COMFY = Path(_cfg["comfy_dir"])                     # installation ComfyUI : input/, output/, custom_nodes/
COMFY_OUTPUT = Path(_cfg["comfy_output_dir"])       # dossier de sortie de l'instance qui rend Alpha Gen
