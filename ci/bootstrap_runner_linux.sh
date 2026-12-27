#!/usr/bin/env bash
# Idempotent bare-metal (NO Docker) GitLab Runner + Lean 4 installer for Linux hosts
# (proxmox Debian 13 host or kyle-desktop WSL2 Ubuntu).
#
# Usage:
#   sudo bash ci/bootstrap_runner_linux.sh \
#     --name proxmox \
#     --tags proxmox,bare-metal,linux,proof-fleet \
#     --url https://gitlab.example.internal \
#     --home /data/gitlab-runner \
#     --token "$GITLAB_RUNNER_AUTH_TOKEN"
#
# Notes:
#   - Uses executor="shell" (strictly NO Docker).
#   - Installs Lean 4 toolchain leanprover/lean4:v4.37.1 under runner $HOME/.elan.
#   - Sets runner concurrency=1 (single job uses full CPU cores inside the job).
set -Eeuo pipefail

RUNNER_NAME=""
RUNNER_TAGS=""
GITLAB_URL="https://gitlab.example.internal"
RUNNER_HOME="/var/lib/gitlab-runner"
RUNNER_USER="gitlab-runner"
RUNNER_TOKEN=""
LEAN_TOOLCHAIN="leanprover/lean4:v4.37.1"
CONCURRENCY="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) RUNNER_NAME="$2"; shift 2 ;;
    --tags) RUNNER_TAGS="$2"; shift 2 ;;
    --url) GITLAB_URL="$2"; shift 2 ;;
    --home) RUNNER_HOME="$2"; shift 2 ;;
    --user) RUNNER_USER="$2"; shift 2 ;;
    --token) RUNNER_TOKEN="$2"; shift 2 ;;
    --lean) LEAN_TOOLCHAIN="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done

if [[ -z "$RUNNER_NAME" || -z "$RUNNER_TAGS" ]]; then
  printf 'Error: --name and --tags are required.\n' >&2
  exit 2
fi

if [[ "${EUID}" -ne 0 ]]; then
  printf 'Error: run as root (or sudo) to create user and install systemd service.\n' >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) DL_ARCH="amd64" ;;
  aarch64|arm64) DL_ARCH="arm64" ;;
  *) printf 'Unsupported arch: %s\n' "$ARCH" >&2; exit 1 ;;
esac

if ! id "$RUNNER_USER" >/dev/null 2>&1; then
  useradd --system --create-home --home-dir "$RUNNER_HOME" --shell /bin/bash "$RUNNER_USER"
fi

mkdir -p "$RUNNER_HOME/builds" "$RUNNER_HOME/cache" /etc/gitlab-runner
chown -R "$RUNNER_USER:$RUNNER_USER" "$RUNNER_HOME"

if [[ ! -x /usr/local/bin/gitlab-runner ]]; then
  curl -fsSL --retry 3 -o /usr/local/bin/gitlab-runner \
    "https://s3.dualstack.us-east-1.amazonaws.com/gitlab-runner-downloads/latest/binaries/gitlab-runner-linux-${DL_ARCH}"
  chmod 0755 /usr/local/bin/gitlab-runner
fi

/usr/local/bin/gitlab-runner --version

if [[ ! -x "$RUNNER_HOME/.elan/bin/lean" ]]; then
  ELAN_TMP="$(mktemp)"
  trap 'rm -f "$ELAN_TMP"' EXIT
  curl -fsSL --retry 3 -o "$ELAN_TMP" https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh
  chmod 0755 "$ELAN_TMP"
  su - "$RUNNER_USER" -c "sh '$ELAN_TMP' -y --default-toolchain '$LEAN_TOOLCHAIN'"
fi

# shellcheck disable=SC2016
su - "$RUNNER_USER" -c 'export PATH="$HOME/.elan/bin:$HOME/.local/bin:$PATH"; lean --version; lake --version; nproc'

if [[ -n "$RUNNER_TOKEN" ]]; then
  REG_ARGS=(
    --non-interactive
    --url "$GITLAB_URL"
    --token "$RUNNER_TOKEN"
    --executor shell
    --name "$RUNNER_NAME"
    --builds-dir "$RUNNER_HOME/builds"
    --cache-dir "$RUNNER_HOME/cache"
    --env "PATH=/usr/local/bin:/usr/bin:/bin:${RUNNER_HOME}/.elan/bin:${RUNNER_HOME}/.local/bin"
  )
  # GitLab Runner 19.x authentication tokens (glrt-*) bind tags server-side.
  if [[ "$RUNNER_TOKEN" != glrt-* ]]; then
    REG_ARGS+=(--tag-list "$RUNNER_TAGS")
  fi
  /usr/local/bin/gitlab-runner register "${REG_ARGS[@]}"

  python3 - "$CONCURRENCY" <<'PY'
import pathlib, re, sys
p = pathlib.Path("/etc/gitlab-runner/config.toml")
s = p.read_text()
conc = sys.argv[1]
s = re.sub(r"^concurrent\s*=\s*\d+", f"concurrent = {conc}", s, count=1, flags=re.M)
p.write_text(s)
PY
fi

/usr/local/bin/gitlab-runner install \
  --user="$RUNNER_USER" \
  --working-directory="$RUNNER_HOME" 2>/dev/null || true
/usr/local/bin/gitlab-runner start || true
/usr/local/bin/gitlab-runner status || true
