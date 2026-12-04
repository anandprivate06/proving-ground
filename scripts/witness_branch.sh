#!/usr/bin/env bash
# Branch handling for .github/workflows/sth-witness.yml: witness state lives on a dedicated
# branch (default "sth-witness") that holds only trust/sth/, so main is never touched.
#   witness_branch.sh prepare DIR   check the branch out into worktree DIR (orphan the first time)
#   witness_branch.sh publish DIR   commit trust/sth in DIR as github-actions[bot] if changed; push
# Environment: WITNESS_BRANCH (sth-witness), WITNESS_REMOTE (origin), WITNESS_REQUIRE_STATE=true
# (the witness is bootstrapped: a missing branch is an error, never a fresh baseline).
set -euo pipefail
branch="${WITNESS_BRANCH:-sth-witness}"
remote="${WITNESS_REMOTE:-origin}"
cmd="${1:?usage: witness_branch.sh prepare|publish DIR}"
dir="${2:?usage: witness_branch.sh prepare|publish DIR}"

case "$cmd" in
  prepare)
    # ls-remote --exit-code: 0 = branch exists, 2 = absent, anything else = could not ask.
    # Only "absent" may create an orphan; an error must never reset the baseline.
    rc=0
    git ls-remote --exit-code --heads "$remote" "refs/heads/$branch" >/dev/null || rc=$?
    case "$rc" in
      0)
        git fetch --quiet "$remote" "refs/heads/$branch"
        git worktree add --quiet -B "$branch" "$dir" FETCH_HEAD
        ;;
      2)
        if [ "${WITNESS_REQUIRE_STATE:-}" = "true" ]; then
          echo "::error::branch $branch is missing but the witness is bootstrapped" >&2
          exit 1
        fi
        echo "Branch $branch does not exist yet: creating it as an orphan."
        git worktree add --quiet --orphan -b "$branch" "$dir"
        ;;
      *)
        echo "::error::cannot list $remote (git ls-remote exit $rc); not guessing" >&2
        exit 1
        ;;
    esac
    mkdir -p "$dir/trust/sth"
    ;;
  publish)
    cd "$dir"
    # Only witness records and the pointer may be published, nothing else.
    # Regular files only (a symlink, even with an allowed name, is rejected).
    bad="$(find trust/sth -mindepth 1 -regextype posix-extended \
      \( ! -type f -o ! -regex 'trust/sth/([0-9]+-[0-9]{8}T[0-9]{6}Z\.json|latest)' \) -print)"
    if [ -n "$bad" ]; then
      echo "::error::unexpected files in trust/sth: $bad" >&2
      exit 1
    fi
    if [ -z "$(git status --porcelain -- trust/sth)" ]; then
      echo "Nothing new to witness."
      exit 0
    fi
    git config user.name "github-actions[bot]"
    git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
    git add -- trust/sth
    if git ls-files -s -- trust/sth | grep -q '^120000 '; then
      echo "::error::refusing to commit a symlink (mode 120000) in trust/sth" >&2
      exit 1
    fi
    git commit --quiet -m "chore(trust): witness STH $(cat trust/sth/latest)"
    git push --quiet "$remote" "HEAD:refs/heads/$branch"
    echo "Pushed to $branch."
    ;;
  *)
    echo "unknown command: $cmd" >&2
    exit 2
    ;;
esac
