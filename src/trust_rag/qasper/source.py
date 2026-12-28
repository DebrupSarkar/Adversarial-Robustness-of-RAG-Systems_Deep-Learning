"""Read the requested raw split, without extracting the archive to disk."""
import json
from pathlib import Path
import tarfile

TRAIN_DEV = "qasper-train-dev-v0.3.tgz"
TEST = "qasper-test-and-evaluator-v0.3.tgz"


def read_split(data, split):
    name = f"qasper-{split}-v0.3.json"
    path = data / (TEST if split == "test" else TRAIN_DEV)
    if (data / name).is_file():
        papers = json.loads((data / name).read_text(encoding="utf-8"))
    else:
        if not path.is_file():
            raise ValueError(f"Missing {path}. Use --data-dir to point to your archives.")
        with tarfile.open(path, "r:gz") as archive:
            matches = [m for m in archive if m.isfile() and Path(m.name).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} in {path}, found {len(matches)}.")
            with archive.extractfile(matches[0]) as member:
                papers = json.load(member)
    if not isinstance(papers, dict) or not papers:
        raise ValueError(f"Expected a nonempty mapping of paper IDs in {name}.")
    return papers
