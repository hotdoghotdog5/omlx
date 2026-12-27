#!/usr/bin/env bash
# Idempotent bare-metal (NO Docker) GitLab Runner + Lean 4 installer for macOS hosts
# (mac-studio M5 Ultra or macbook M5 Pro).
#
# Usage:
#   bash ci/bootstrap_runner_macos.sh \
#     --name macbook \
#     --tags macbook,bare-metal,apple-silicon,proof-fleet \
#     --url https://gitlab.example.internal \
#     --token "$GITLAB_RUNNER_AUTH_TOKEN"
#
# Notes:
#   - Uses executor="shell" (strictly NO Docker).
#   - Installs gitlab-runner in ~/.local/bin (no sudo required).
#   - Installs Lean 4 leanprover/lean4:v4.37.1 under ~/.elan.
#   - Sets concurrent = 1 in ~/.gitlab-runner/config.toml (critical for mac-studio GPU mutex).
set -Eeuo pipefail

RUNNER_NAME=""
RUNNER_TAGS=""
GITLAB_URL="https://gitlab.example.internal"
RUNNER_TOKEN=""
LEAN_TOOLCHAIN="leanprover/lean4:v4.37.1"
CONCURRENCY="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) RUNNER_NAME="$2"; shift 2 ;;
    --tags) RUNNER_TAGS="$2"; shift 2 ;;
    --url) GITLAB_URL="$2"; shift 2 ;;
    --token) RUNNER_TOKEN="$2"; shift 2 ;;
    --lean) LEAN_TOOLCHAIN="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done

if [[ -z "$RUNNER_NAME" ]]; then
  printf 'Error: --name is required.\n' >&2
  exit 2
fi

ARCH="$(uname -m)"
case "$ARCH" in
  arm64) DL_ARCH="arm64" ;;
  x86_64) DL_ARCH="amd64" ;;
  *) printf 'Unsupported macOS arch: %s\n' "$ARCH" >&2; exit 1 ;;
esac

mkdir -p "$HOME/.local/bin" "$HOME/.gitlab-runner/builds" "$HOME/.gitlab-runner/cache"

if [[ ! -x "$HOME/.local/bin/gitlab-runner" ]]; then
  curl -fsSL --retry 3 -o "$HOME/.local/bin/gitlab-runner" \
    "https://s3.dualstack.us-east-1.amazonaws.com/gitlab-runner-downloads/latest/binaries/gitlab-runner-darwin-${DL_ARCH}"
  chmod 0755 "$HOME/.local/bin/gitlab-runner"
fi

"$HOME/.local/bin/gitlab-runner" --version

if [[ ! -x "$HOME/.elan/bin/lean" ]]; then
  ELAN_TMP="$(mktemp)"
  trap 'rm -f "$ELAN_TMP"' EXIT
  curl -fsSL --retry 3 -o "$ELAN_TMP" https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh
  chmod 0755 "$ELAN_TMP"
  sh "$ELAN_TMP" -y --default-toolchain "$LEAN_TOOLCHAIN"
fi

export PATH="$PATH:$HOME/.elan/bin:$HOME/.local/bin:/opt/homebrew/bin"
lean --version
lake --version
sysctl -n hw.ncpu

if [[ -n "$RUNNER_TOKEN" ]]; then
  REG_ARGS=(
    --non-interactive
    --url "$GITLAB_URL"
    --token "$RUNNER_TOKEN"
    --executor shell
    --name "$RUNNER_NAME"
    --config "$HOME/.gitlab-runner/config.toml"
    --builds-dir "$HOME/.gitlab-runner/builds"
    --cache-dir "$HOME/.gitlab-runner/cache"
    --env "PATH=${HOME}/.elan/bin:${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
  )
  # GitLab Runner 19.x authentication tokens (glrt-*) bind tags server-side.
  if [[ -n "$RUNNER_TAGS" && "$RUNNER_TOKEN" != glrt-* ]]; then
    REG_ARGS+=(--tag-list "$RUNNER_TAGS")
  fi
  "$HOME/.local/bin/gitlab-runner" register "${REG_ARGS[@]}"

  python3 - "$HOME/.gitlab-runner/config.toml" "$CONCURRENCY" <<'PY'
import pathlib, re, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
conc = sys.argv[2]
s = re.sub(r"^concurrent\s*=\s*\d+", f"concurrent = {conc}", s, count=1, flags=re.M)
p.write_text(s)
PY

  "$HOME/.local/bin/gitlab-runner" install --working-directory "$HOME/.gitlab-runner" --config "$HOME/.gitlab-runner/config.toml" 2>/dev/null || true
  "$HOME/.local/bin/gitlab-runner" start || true
  "$HOME/.local/bin/gitlab-runner" status || true
fi
