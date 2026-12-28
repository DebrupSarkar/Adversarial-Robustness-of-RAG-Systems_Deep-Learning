"""Small, model-independent JSON files for the command-line workflows."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs" / "qasper"


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
