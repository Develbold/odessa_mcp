#!/usr/bin/env bash
# Run the upstream odessa_search_tool test suite at one commit, off a
# throwaway worktree so the operator's checkout (and its uncommitted edits)
# is never touched.
#
# The full repository tree must be present: several upstream tests read
# repository-neighbourhood files (README.md, docs/, .githooks), so a partial
# copy fails ~97 environment tests. A git worktree carries the tracked tree
# whole. pytest, python-gedcom, and rich live only in upstream's dev extra.
#
# Usage: scripts/run_upstream_suite.sh <commit>
set -euo pipefail

# Upstream v0.3.0 @ 3b6093f95d549f1818cf22ad94e80b2f3ab22f31 is the
# GPL-3.0-or-later floor: earlier trees are unlicensed and must not be pinned.
GPL_FLOOR=3b6093f95d549f1818cf22ad94e80b2f3ab22f31

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <upstream-commit>" >&2
  exit 2
fi

upstream_dir=${ODESSA_SEARCH_TOOL_DIR:?set ODESSA_SEARCH_TOOL_DIR to an odessa_search_tool checkout}

if ! git -C "$upstream_dir" rev-parse --git-dir >/dev/null 2>&1; then
  echo "error: no git checkout at $upstream_dir (set ODESSA_SEARCH_TOOL_DIR)" >&2
  exit 1
fi

sha=$(git -C "$upstream_dir" rev-parse --verify --quiet "$1^{commit}") || {
  echo "error: $1 is not a commit in $upstream_dir" >&2
  exit 1
}

if ! git -C "$upstream_dir" merge-base --is-ancestor "$GPL_FLOOR" "$sha"; then
  echo "error: $sha predates the GPL-3.0-or-later floor ($GPL_FLOOR)" >&2
  exit 1
fi

tmp_root=$(mktemp -d "${TMPDIR:-/tmp}/odessa-upstream-suite.XXXXXX")
tree=$tmp_root/tree

cleanup() {
  cd "$tmp_root" 2>/dev/null || true
  git -C "$upstream_dir" worktree remove --force "$tree" >/dev/null 2>&1 || rm -rf "$tree"
  rm -rf "$tmp_root"
}
trap cleanup EXIT

git -C "$upstream_dir" worktree add --detach "$tree" "$sha"

missing=0
for required in README.md docs tests .githooks pyproject.toml .git; do
  if [[ ! -e "$tree/$required" ]]; then
    echo "error: upstream tree is missing $required; the full repository tree must be present" >&2
    missing=1
  fi
done
[[ $missing -eq 0 ]] || exit 1

cd "$tree"

uv sync --extra dev
uv run pytest -q
