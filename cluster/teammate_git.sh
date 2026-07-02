#!/usr/bin/env bash
# One-time git setup for SeeWeedZ teammates on JURECA.
#
# The shared repo lives in the team owner's scratch dir and every file is owned
# by the owner, so each teammate needs two one-time things to use git here:
#   1. mark the repo "safe" (git 2.35+ dubious-ownership guard), and
#   2. register their OWN GitHub credential (the owner's token is private).
#
# Read-only git (log / status / diff / checkout) already works without step 2;
# only pull / fetch / push need a credential.
#
# Run once, interactively, as yourself on the cluster:
#   bash cluster/teammate_git.sh
#
# Idempotent: re-running skips whatever is already configured.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "Shared repo: $REPO_DIR"

# 1. Mark the repo safe (its files are owned by the team owner, not you) ------
if git config --global --get-all safe.directory 2>/dev/null | grep -qxF "$REPO_DIR"; then
  echo "[ok]  safe.directory already set."
else
  git config --global --add safe.directory "$REPO_DIR"
  echo "[+]   Added safe.directory $REPO_DIR"
fi

# 2. Your own GitHub credential for pull / fetch / push ----------------------
if GIT_TERMINAL_PROMPT=0 git -C "$REPO_DIR" ls-remote --heads origin >/dev/null 2>&1; then
  echo "[ok]  origin already reachable with your existing credentials."
else
  echo
  echo "You need a GitHub Personal Access Token with 'Contents: read and write'"
  echo "on NinjaTuna007/cispa-final-hack. Input below is hidden."
  read -r -p "  GitHub username: " GH_USER
  read -r -s -p "  GitHub PAT: " GH_PAT; echo
  if [[ -z "${GH_PAT}" ]]; then
    echo "[skip] No token entered - pull/push will keep prompting until you set one." >&2
  else
    git config --global credential.helper store
    printf 'protocol=https\nhost=github.com\nusername=%s\npassword=%s\n' "${GH_USER:-git}" "${GH_PAT}" \
      | git credential approve
    chmod 600 "${HOME}/.git-credentials" 2>/dev/null || true
    echo "[+]   Stored your github.com credential in ~/.git-credentials (chmod 600)."
  fi
fi

# 3. Verify ------------------------------------------------------------------
echo
echo "Branch: $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
echo "HEAD:   $(git -C "$REPO_DIR" log --oneline -1 2>/dev/null || echo '?')"
if GIT_TERMINAL_PROMPT=0 git -C "$REPO_DIR" ls-remote --heads origin master >/dev/null 2>&1; then
  echo "[ok]  origin reachable - 'git pull' / 'git push' will work from $REPO_DIR."
else
  echo "[warn] origin not reachable non-interactively; re-check your token." >&2
fi

cat <<EOF

You're set. From the repo you can now:
  cd $REPO_DIR
  git pull
  source task2/env/.venv/bin/activate    # or task1/ , task3/
Data + model weights are already in place under task*/dataset (symlinked to the
shared downloads); run ./setup_local.sh only if you need to (re)fetch anything.
EOF
