#!/usr/bin/env bash
# Branch handling for .github/workflows/sth-witness.yml: witness state lives on a dedicated
# branch (default "sth-witness") that holds only trust/sth/, so main is never touched.
#   witness_branch.sh prepare DIR   check the branch out into worktree DIR (orphan the first time)
#   witness_branch.sh publish DIR   commit trust/sth in DIR as github-actions[bot] if changed; push
set -euo pipefail
branch="${WITNESS_BRANCH:-sth-witness}"
remote="${WITNESS_REMOTE:-origin}"
cmd="${1:?usage: witness_branch.sh prepare|publish DIR}"
dir="${2:?usage: witness_branch.sh prepare|publish DIR}"

case "$cmd" in
  prepare)
    if git fetch --quiet "$remote" "$branch" 2>/dev/null; then
      git worktree add --quiet -B "$branch" "$dir" "FETCH_HEAD"
    else
      echo "Branch $branch does not exist yet: creating it as an orphan."
      git worktree add --quiet --orphan -b "$branch" "$dir"
    fi
    mkdir -p "$dir/trust/sth"
    ;;
  publish)
    cd "$dir"
    if [ -z "$(git status --porcelain -- trust/sth)" ]; then
      echo "Nothing new to witness."
      exit 0
    fi
    git config user.name "github-actions[bot]"
    git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
    git add -- trust/sth
    git commit --quiet -m "chore(trust): witness STH $(cat trust/sth/latest)"
    git push --quiet "$remote" "HEAD:refs/heads/$branch"
    echo "Pushed to $branch."
    ;;
  *)
    echo "unknown command: $cmd" >&2
    exit 2
    ;;
esac
