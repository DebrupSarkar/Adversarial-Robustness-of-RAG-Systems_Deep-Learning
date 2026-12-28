#!/usr/bin/env bash
# Stage project source and documentation, commit, then push the current branch.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
fail() { echo "$*" >&2; exit 1; }
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: bash git_push.sh [--dry-run | "Commit message"]'
    echo 'Stages project code and documentation. Requires a clean staging area.'
    exit 0
fi
(($# <= 1)) || fail 'Quote the commit message as a single argument.'
preview=false
if [[ "${1:-}" == --dry-run ]]; then preview=true; fi
message=${1:-"Update Trust-RAG retrieval project $(date '+%Y-%m-%d %H:%M')"}
[[ "$message" != -* || "$preview" == true ]] || fail 'Unknown option. See --help.'
[[ "$message" =~ [^[:space:]] ]] || fail 'A non-empty message is required.'
[[ "$(git rev-parse --show-toplevel)" == "$(pwd -P)" ]] || fail 'Place this file at the Git repository root.'
branch=$(git symbolic-ref --short -q HEAD) || fail 'Check out a branch before pushing.'
repo='DebrupSarkar/Adversarial-Robustness-of-RAG-Systems_Deep-Learning'
remote=$(git remote get-url --push --all origin) || fail 'Configure origin for the project first.'
case "${remote%.git}" in
    "https://github.com/$repo"|"git@github.com:$repo"|"ssh://git@github.com/$repo") ;;
    *) fail "Expected a single origin push URL for github.com/$repo. Check git remote -v." ;;
esac
for state in MERGE_HEAD CHERRY_PICK_HEAD REVERT_HEAD rebase-merge rebase-apply; do
    [[ ! -e "$(git rev-parse --git-path "$state")" ]] || fail 'Complete the current Git operation first.'
done
git diff --cached --quiet -- || fail 'You already have staged changes. Commit or unstage them before using this script.'

# Limit automatic staging to source, scripts, known config files and documentation.
paths=(
    ':(glob)src/**/*.py' ':(glob)tests/**/*.py' ':(glob)*.sh'
    ':(glob)*.md' ':(glob)requirements*.txt' ':(glob)docs/**/*.md'
    .gitignore pyproject.toml config/config.json config/tokenizer_config.json config/tokenizer.json
    ':(exclude,glob,icase)**/*secret*' ':(exclude,glob,icase)**/*credential*'
    ':(exclude,glob,icase)**/*private_key*' ':(exclude,glob)**/.venv/**'
)
list=$(mktemp)
trap 'rm -f -- "$list"' EXIT
git ls-files --cached --others --exclude-standard -z -- "${paths[@]}" > "$list"
echo "Destination: $repo ($branch)"
if [[ -s "$list" ]]; then
    if [[ "$preview" == true ]]; then
        git --literal-pathspecs add --dry-run -A --pathspec-from-file="$list" --pathspec-file-nul
    else
        git --literal-pathspecs add -A --pathspec-from-file="$list" --pathspec-file-nul
    fi
fi
if [[ "$preview" == true ]]; then
    echo 'Preview only. A normal run also pushes any existing local commits on this branch.'
    exit 0
fi
if git diff --cached --quiet --; then
    echo 'No new eligible changes. Checking for commits to push.'
else
    git diff --cached --stat
    git commit -m "$message"
fi
git rev-parse --verify -q HEAD >/dev/null || fail 'No commits to push.'
if ! git push --set-upstream origin "HEAD:refs/heads/$branch"; then
    fail "Push failed. Your local commits are saved. Check permissions and remote changes, then retry."
fi
