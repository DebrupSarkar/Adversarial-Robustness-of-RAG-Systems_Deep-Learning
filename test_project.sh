#!/usr/bin/env bash
# Run the unit suite and exercise the public retrieval CLI on a few dev papers.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-}" in
    --dense) args=() ;;
    "") args=(--bm25) ;;
    -h|--help) echo 'Usage: bash test_project.sh [--dense]'; exit 0 ;;
    *) echo 'Usage: bash test_project.sh [--dense]' >&2; exit 2 ;;
esac
if (($# > 1)); then echo 'Expected at most one argument.' >&2; exit 2; fi
[[ -f tests/test_baseline.py && -f run_project.sh ]] || { echo 'Extract the full bundle into the repository root.' >&2; exit 1; }
python=python3
if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    python="$VIRTUAL_ENV/bin/python"
elif [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
fi
echo 'Running unit tests and the saved-baseline check when available...'
"$python" -m unittest discover -s tests -p 'test_*.py' -v
echo 'Running a smoke test on up to three eligible development papers...'
bash run_project.sh "${args[@]}" --limit-papers 3
echo 'Test run finished successfully.'
