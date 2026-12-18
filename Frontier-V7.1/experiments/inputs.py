"""Input inventories for reproducible experiments, relative to this distribution."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def study_inputs(*modules):
    files = [ROOT / "run.py", Path(__file__).resolve()]
    files.extend((ROOT / "frontier").rglob("*.py"))
    files.extend((ROOT / "data/profiles").glob("*.json"))
    for module in modules:
        files.extend((ROOT / "experiments" / module).glob("*.py"))
    return sorted(set(files))
