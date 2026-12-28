#!/usr/bin/env bash
# Run the current Trust-RAG retrieval pipeline from any working directory.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

method=both
rebuild=false
options=()
while (($#)); do
    case "$1" in
        --bm25) method=bm25 ;;
        --rebuild) rebuild=true ;;
        --limit-papers|--batch-size|--k|--device)
            if (($# < 2)); then echo "Missing value for $1" >&2; exit 2; fi
            options+=("$1" "$2")
            shift ;;
        -h|--help)
            echo "Usage: bash run_project.sh [--bm25] [--rebuild] [--limit-papers N] [--batch-size N] [--device cpu|cuda] [--k N]"
            echo "Default: reuse prepared train/dev files, then compare BM25 and BGE on dev."
            exit 0 ;;
        *) echo "Unknown option: $1. See --help." >&2; exit 2 ;;
    esac
    shift
done

for file in src/prepare_qasper.py src/evaluate_retrieval.py; do
    [[ -f "$file" ]] || { echo "Missing $file. Extract the full TrustRAG bundle into the repository root." >&2; exit 1; }
done
python=python3
if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    python="$VIRTUAL_ENV/bin/python"
elif [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
fi
"$python" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else "Use Python 3.10 or newer.")'

for split in train dev; do
    for file in paragraphs.jsonl questions.jsonl; do
        [[ -s "outputs/qasper/$split/$file" ]] || rebuild=true
    done
done
if [[ "$rebuild" == true ]]; then
    echo "Preparing QASPER train and dev splits..."
    "$python" src/prepare_qasper.py
else
    echo "Reusing prepared QASPER train and dev splits."
fi

if [[ "$method" == both ]]; then
    [[ -s requirements-dense.txt ]] || { echo "Missing requirements-dense.txt" >&2; exit 1; }
    if [[ "$python" == python3 ]]; then
        echo "Creating .venv for the retrieval dependencies..."
        python3 -m venv .venv
        python=.venv/bin/python
    fi
    if ! "$python" -c 'import faiss; from sentence_transformers import SentenceTransformer' 2>/dev/null; then
        echo "Installing dense retrieval dependencies in the virtual environment..."
        "$python" -m pip install -r requirements-dense.txt
    fi
fi

exec "$python" src/evaluate_retrieval.py --split dev --method "$method" "${options[@]}"
