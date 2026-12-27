#!/usr/bin/env bash
# Hardened idempotent provisioning script for GitLab CE on VM 130 (gitlab.example.internal).
#
# Security defaults (DEV-02 / DEV-03):
#   - Default mode NEVER mints a `root` (is_admin: true) Personal Access Token!
#   - Mints/rotates two project-scoped, non-admin Project Access Tokens on `dsp41/omlx`
#     (default project_id=2):
#       1. `omlx-ci-local-maintainer` (Maintainer, access_level: 40, scopes: api,read_repository,write_repository)
#          saved locally to ~/.config/omlx-ci/gitlab_token (mode 0600)
#       2. `omlx-ci-api-reporter` (Reporter, access_level=20, scope: api)
#          stored as CI/CD variable GITLAB_API_TOKEN with protected=True, masked=True, raw=True
#          so it is never exposed to unprotected MR branches.
#          Gate 5 uses zero-privilege Tailscale CLI / ping liveness discovery without needing
#          a GitLab API token, and Gate 6 publishes `ci_merge_report.md` artifact on all MR
#          pipelines and posts MR notes (`/merge_requests/<iid>/notes`) when GITLAB_API_TOKEN
#          is available on protected pipelines.
#          Reporter (access_level=20) cannot push code, edit CI variables, trigger protected
#          pipelines, or merge MRs.
#          CI_BYPASS_HUMAN_REVIEW defaults to "0" and remains strictly protected=True; Gate 6
#          fails closed if CI_BYPASS_HUMAN_REVIEW=1 is ever set without a Maintainer token.
#   - Initial group/project/runner creation requires explicit `--danger-bootstrap-root`,
#     which mints a 1-day temporary root bootstrap PAT (`omlx-ci-temp-bootstrap`), NEVER
#     writes it to ~/.config/omlx-ci/gitlab_token, and REVOKES it immediately via an EXIT trap.
#
# Run from mac-studio (ZERO secrets printed to stdout):
#   bash ci/provision_gitlab_project_and_runners.sh
#   bash ci/provision_gitlab_project_and_runners.sh --danger-bootstrap-root
set -Eeuo pipefail

GITLAB_URL="${GITLAB_URL:-https://gitlab.example.internal}"
PROXMOX_SSH="${PROXMOX_SSH:-root@proxmox.example.internal}"
PROXMOX_PORT="${PROXMOX_PORT:-2255}"
VMID="${GITLAB_VMID:-130}"
PROJECT_PATH="${GITLAB_PROJECT_PATH:-dsp41/omlx}"
CFG_DIR="${HOME}/.config/omlx-ci"
DANGER_BOOTSTRAP_ROOT=0

while (($# > 0)); do
  case "$1" in
    --danger-bootstrap-root)
      DANGER_BOOTSTRAP_ROOT=1
      shift
      ;;
    -h|--help)
      awk 'NR>1 { if (/^#/) { print } else { exit } }' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! "${PROJECT_PATH}" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  echo "ERROR: invalid PROJECT_PATH '${PROJECT_PATH}' (expected namespace/project matching ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$)" >&2
  exit 2
fi
IFS='/' read -r _pp_ns _pp_proj <<< "${PROJECT_PATH}"
if [[ "${_pp_ns}" == "." || "${_pp_ns}" == ".." || "${_pp_proj}" == "." || "${_pp_proj}" == ".." ]]; then
  echo "ERROR: invalid PROJECT_PATH '${PROJECT_PATH}' (. and .. path segments are forbidden)" >&2
  exit 2
fi

mkdir -p "${CFG_DIR}"
chmod 700 "${CFG_DIR}"

TMP_JSON="$(mktemp)"
chmod 600 "${TMP_JSON}"
BOOTSTRAP_REVOKED=0

revoke_temp_bootstrap_root() {
  if [[ "${DANGER_BOOTSTRAP_ROOT}" -eq 1 && "${BOOTSTRAP_REVOKED}" -eq 0 ]]; then
    BOOTSTRAP_REVOKED=1
    local rev_b64 rev_out
    rev_b64="$(base64 <<'RUBY' | tr -d '\n'
root = User.find_by!(username: "root")
root.personal_access_tokens.active.where(name: "omlx-ci-temp-bootstrap").find_each(&:revoke!)
puts("TEMP_BOOTSTRAP_REVOKED=1")
RUBY
)"
    if ! rev_out="$(ssh -o BatchMode=yes -p "${PROXMOX_PORT}" "${PROXMOX_SSH}" \
      "qm guest exec ${VMID} --timeout 60 -- bash -lc 'printf %s ${rev_b64} | base64 -d | docker exec -i gitlab-ce gitlab-rails runner -'")"; then
      echo "ERROR: ssh failed during revocation of omlx-ci-temp-bootstrap" >&2
      return 1
    fi
    if ! printf '%s' "${rev_out}" | python3 -c '
import json, sys
try:
    raw = json.load(sys.stdin)
except Exception as exc:
    print(f"ERROR: invalid JSON from qm guest exec during bootstrap revoke: {exc}", file=sys.stderr)
    sys.exit(1)
if not isinstance(raw, dict):
    print("ERROR: qm guest exec revoke JSON root is not an object", file=sys.stderr)
    sys.exit(1)
ec = raw.get("exitcode")
if type(ec) is not int or ec != 0:
    print(f"ERROR: qm guest exec revoke exited {ec!r}", file=sys.stderr)
    sys.exit(1)
out_data = raw.get("out-data")
if not isinstance(out_data, str) or "TEMP_BOOTSTRAP_REVOKED=1" not in out_data:
    print("ERROR: missing TEMP_BOOTSTRAP_REVOKED=1 confirmation in qm guest exec stdout", file=sys.stderr)
    sys.exit(1)
'; then
      return 1
    fi
  fi
  return 0
}

cleanup() {
  local rc=$?
  if ! revoke_temp_bootstrap_root; then
    if [[ "${rc}" -eq 0 ]]; then
      rc=1
    fi
  fi
  rm -f "${TMP_JSON}"
  exit "${rc}"
}
trap cleanup EXIT

PROJ_PATH_B64="$(printf '%s' "${PROJECT_PATH}" | base64 | tr -d '\n')"
DOCKER_ENV_ARGS=""
if [[ "${DANGER_BOOTSTRAP_ROOT}" -eq 1 ]]; then
  echo "[Provision] WARNING: --danger-bootstrap-root enabled; temporary 1-day root PAT will be revoked on exit." >&2
  RUBY_B64="$(base64 <<'RUBY' | tr -d '\n'
require "json"
# DEV-04: GitLab CE defaults max_artifacts_size to 1 MB, rejecting the ~1.2 MB
# Gate 1b compiled .so artifact archive; set idempotently to 100 MB.
if ApplicationSetting.current.max_artifacts_size != 100
  ApplicationSetting.current.update!(max_artifacts_size: 100)
end
root = User.find_by!(username: "root")
tok_name = "omlx-ci-temp-bootstrap"
root.personal_access_tokens.active.where(name: tok_name).find_each(&:revoke!)
attrs = {
  name: tok_name,
  scopes: ["api", "read_repository", "write_repository"],
  expires_at: 1.day.from_now.to_date
}
if PersonalAccessToken.column_names.include?("organization_id")
  org_id = (root.respond_to?(:organization_id) && root.organization_id) ||
           (defined?(Organizations::Organization) && Organizations::Organization.first&.id) || 1
  attrs[:organization_id] = org_id
end
pat = root.personal_access_tokens.create!(attrs)
puts("PAT_JSON=" + JSON.generate({ mode: "bootstrap_root", bootstrap_pat: pat.token }))
RUBY
)"
else
  # Default safe path: NEVER mint a root admin PAT. Mint/rotate strictly non-admin
  # project-scoped tokens (Maintainer access_level: 40 + Reporter access_level: 20).
  # Static single-quoted heredoc avoids any shell/Ruby string interpolation.
  DOCKER_ENV_ARGS="-e OMLX_PROJECT_PATH_B64=${PROJ_PATH_B64}"
  RUBY_B64="$(base64 <<'RUBY' | tr -d '\n'
require "base64"
require "json"
# DEV-04: GitLab CE defaults max_artifacts_size to 1 MB, rejecting the ~1.2 MB
# Gate 1b compiled .so artifact archive; set idempotently to 100 MB.
if ApplicationSetting.current.max_artifacts_size != 100
  ApplicationSetting.current.update!(max_artifacts_size: 100)
end
proj_path = Base64.strict_decode64(ENV.fetch("OMLX_PROJECT_PATH_B64"))
proj = Project.find_by_full_path(proj_path)
if proj.nil?
  warn("ERROR: project #{proj_path} does not exist. Re-run with --danger-bootstrap-root once to bootstrap.")
  exit(3)
end
root = User.find_by!(username: "root")

def rotate_project_token(admin_user, project, name, access_level, scopes, days = 180)
  # Atomic create-before-revoke: record old active token IDs, mint replacement first,
  # verify success, and only then revoke the prior tokens.
  old_token_ids = []
  project.project_members.includes(:user).each do |m|
    u = m.user
    next unless u&.project_bot?
    u.personal_access_tokens.active.where(name: name).pluck(:id).each do |tid|
      old_token_ids << tid
    end
  end
  params = {
    name: name,
    access_level: access_level,
    scopes: scopes,
    expires_at: days.days.from_now.to_date
  }
  svc = ResourceAccessTokens::CreateService.new(admin_user, project, params).execute
  raise "Failed creating #{name}: #{svc.message}" unless svc.success?
  new_pat = svc.payload[:access_token]
  raise "Created #{name} with empty token" if new_pat.nil? || new_pat.token.to_s.empty?
  PersonalAccessToken.where(id: old_token_ids).where.not(id: new_pat.id).find_each(&:revoke!) unless old_token_ids.empty?
  new_pat.token
end

maint_tok = rotate_project_token(
  root, proj, "omlx-ci-local-maintainer", 40, ["api", "read_repository", "write_repository"], 180
)
rep_tok = rotate_project_token(
  root, proj, "omlx-ci-api-reporter", 20, ["api"], 180
)
puts("PAT_JSON=" + JSON.generate({
  mode: "project_scoped",
  project_id: proj.id,
  project_path: proj.full_path,
  maintainer_pat: maint_tok,
  reporter_pat: rep_tok
}))
RUBY
)"
fi

# Single-layer remote command: base64 payload contains strictly [A-Za-z0-9+/=] (zero quoting issues).
ssh -o BatchMode=yes -p "${PROXMOX_PORT}" "${PROXMOX_SSH}" \
  "qm guest exec ${VMID} --timeout 120 -- bash -lc 'printf %s ${RUBY_B64} | base64 -d | docker exec -i ${DOCKER_ENV_ARGS} gitlab-ce gitlab-rails runner -'" \
  > "${TMP_JSON}"

python3 - "${CFG_DIR}" "${TMP_JSON}" "${GITLAB_URL}" "${PROJECT_PATH}" "${DANGER_BOOTSTRAP_ROOT}" <<'PY'
from __future__ import annotations

import datetime
import json
import os
import pathlib
import sys
import urllib.error
import urllib.parse
import urllib.request

cfg = pathlib.Path(sys.argv[1])
tmp_json = pathlib.Path(sys.argv[2])
gitlab_url = sys.argv[3].rstrip("/")
project_path = sys.argv[4]
bootstrap_root = sys.argv[5] == "1"

raw = json.loads(tmp_json.read_text(encoding="utf-8"))
if raw.get("exitcode") != 0:
    print(
        f"ERROR qm guest exec exitcode={raw.get('exitcode')}\n"
        f"STDERR:\n{raw.get('err-data', '')[:2000]}\n"
        f"STDOUT:\n{raw.get('out-data', '')[:2000]}",
        file=sys.stderr,
    )
    sys.exit(1)

pat_lines = [ln for ln in raw.get("out-data", "").splitlines() if ln.startswith("PAT_JSON=")]
if not pat_lines:
    print(f"ERROR: missing PAT_JSON in runner stdout:\n{raw.get('out-data', '')[:1500]}", file=sys.stderr)
    sys.exit(1)

pat_payload = json.loads(pat_lines[-1].split("PAT_JSON=", 1)[1])


def make_api(token: str):
    def _api(method: str, path: str, body: dict | None = None):
        url = f"{gitlab_url}/api/v4{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"PRIVATE-TOKEN": token, "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                txt = resp.read().decode("utf-8")
                return resp.status, (json.loads(txt) if txt.strip() else None)
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")
            return e.code, err_txt

    return _api


def upsert_ci_var(api_fn, proj_id: int, key: str, value: str, *, protected: bool, masked: bool) -> None:
    payload = {
        "key": key,
        "value": value,
        "protected": protected,
        "masked": masked,
        "raw": True,
        "variable_type": "env_var",
    }
    quoted_key = urllib.parse.quote(key, safe="")
    st, body_g = api_fn("GET", f"/projects/{proj_id}/variables/{quoted_key}")
    if st == 200:
        st_u, body_u = api_fn("PUT", f"/projects/{proj_id}/variables/{quoted_key}", payload)
        if st_u != 200:
            print(f"ERROR updating CI variable {key}: HTTP {st_u} {body_u}", file=sys.stderr)
            sys.exit(1)
    elif st == 404:
        st_c, body_c = api_fn("POST", f"/projects/{proj_id}/variables", payload)
        if st_c not in (200, 201):
            print(f"ERROR creating CI variable {key}: HTTP {st_c} {body_c}", file=sys.stderr)
            sys.exit(1)
    else:
        raise RuntimeError(f"ERROR fetching CI variable {key}: HTTP {st} {body_g}")


def rotate_project_access_token_api(api_fn, proj_id: int, name: str, access_level: int, scopes: list[str], days: int = 180) -> str:
    # Atomic create-before-revoke: record old active token IDs, create replacement first,
    # verify creation succeeded, and only then delete prior tokens.
    old_ids: list[int] = []
    for page in range(1, 21):
        st_l, existing = api_fn("GET", f"/projects/{proj_id}/access_tokens?per_page=100&page={page}")
        if st_l != 200 or not isinstance(existing, list):
            print(
                f"ERROR listing project access tokens for {name} (page={page}): HTTP {st_l} {existing}",
                file=sys.stderr,
            )
            sys.exit(1)
        if not existing:
            break
        for tok in existing:
            if isinstance(tok, dict) and tok.get("name") == name and tok.get("active", True):
                old_ids.append(tok["id"])
        if len(existing) < 100:
            break
    expires_at = (datetime.date.today() + datetime.timedelta(days=days)).isoformat()
    st_c, created = api_fn(
        "POST",
        f"/projects/{proj_id}/access_tokens",
        {
            "name": name,
            "scopes": scopes,
            "access_level": access_level,
            "expires_at": expires_at,
        },
    )
    if st_c not in (200, 201) or not isinstance(created, dict) or not created.get("token"):
        print(f"ERROR creating project access token {name}: HTTP {st_c} {created}", file=sys.stderr)
        sys.exit(1)
    new_id = created.get("id")
    for oid in old_ids:
        if oid != new_id:
            st_d, body_d = api_fn("DELETE", f"/projects/{proj_id}/access_tokens/{oid}")
            if st_d not in (200, 204):
                print(
                    f"ERROR revoking old project access token {name} id={oid}: HTTP {st_d} {body_d}",
                    file=sys.stderr,
                )
                sys.exit(1)
    return str(created["token"])


proj_enc = urllib.parse.quote(project_path, safe="")
if bootstrap_root:
    api = make_api(pat_payload["bootstrap_pat"])
    ns_path = project_path.split("/", 1)[0]
    st, grp = api("GET", f"/groups/{urllib.parse.quote(ns_path, safe='')}")
    if st == 404:
        st, grp = api("POST", "/groups", {"name": ns_path, "path": ns_path, "visibility": "private"})
    if st not in (200, 201) or not isinstance(grp, dict):
        print(f"ERROR creating/fetching group {ns_path}: HTTP {st} {grp}", file=sys.stderr)
        sys.exit(1)
    st, proj = api("GET", f"/projects/{proj_enc}")
    if st == 404:
        proj_name = project_path.split("/", 1)[-1]
        st, proj = api(
            "POST",
            "/projects",
            {
                "name": proj_name,
                "path": proj_name,
                "namespace_id": grp["id"],
                "visibility": "private",
                "initialize_with_readme": False,
            },
        )
    if st not in (200, 201) or not isinstance(proj, dict):
        print(f"ERROR creating/fetching project {project_path}: HTTP {st} {proj}", file=sys.stderr)
        sys.exit(1)
    proj_id = int(proj["id"])
    # Mint non-admin project-scoped tokens and NEVER persist bootstrap root PAT to disk!
    maint_pat = rotate_project_access_token_api(
        api, proj_id, "omlx-ci-local-maintainer", 40, ["api", "read_repository", "write_repository"], 180
    )
    reporter_pat = rotate_project_access_token_api(
        api, proj_id, "omlx-ci-api-reporter", 20, ["api"], 180
    )
else:
    maint_pat = str(pat_payload["maintainer_pat"])
    reporter_pat = str(pat_payload["reporter_pat"])
    api = make_api(maint_pat)
    st, proj = api("GET", f"/projects/{proj_enc}")
    if st != 200 or not isinstance(proj, dict):
        print(f"ERROR fetching project {project_path}: HTTP {st} {proj}", file=sys.stderr)
        sys.exit(1)
    proj_id = int(proj["id"])

# Persist ONLY the non-admin project-scoped Maintainer token (access_level: 40).
tok_file = cfg / "gitlab_token"
tok_file.write_text(maint_pat + "\n", encoding="utf-8")
os.chmod(tok_file, 0o600)

# Configure GITLAB_API_TOKEN as protected=true, masked=true, raw=true Reporter (access_level: 20) token
# so it is never exposed to unprotected MR branches (Gate 5 uses zero-privilege discovery; Gate 6
# publishes ci_merge_report.md artifact on all MR pipelines and posts MR notes on protected pipelines).
upsert_ci_var(api, proj_id, "GITLAB_API_TOKEN", reporter_pat, protected=True, masked=True)
# Keep CI_BYPASS_HUMAN_REVIEW strictly protected=true (default "0" -> mandatory human review).
upsert_ci_var(api, proj_id, "CI_BYPASS_HUMAN_REVIEW", "0", protected=True, masked=False)

# 2. Enforce strict merge checks on project
st, proj = api(
    "PUT",
    f"/projects/{proj_id}",
    {
        "only_allow_merge_if_pipeline_succeeds": True,
        "only_allow_merge_if_all_discussions_are_resolved": True,
        "merge_method": "ff",
    },
)
if st != 200 or not isinstance(proj, dict):
    print(f"ERROR updating project merge checks: HTTP {st} {proj}", file=sys.stderr)
    sys.exit(1)

# 3. Idempotently ensure 4 bare-metal project runners (load existing tokens if already provisioned)
tok_json_path = cfg / "runner_tokens.json"
existing_tokens: dict[str, str] = {}
if tok_json_path.is_file():
    try:
        existing_tokens = json.loads(tok_json_path.read_text(encoding="utf-8"))
    except Exception:
        existing_tokens = {}

st, proj_runners = api("GET", f"/projects/{proj_id}/runners?per_page=100")
if st != 200 or not isinstance(proj_runners, list):
    print(f"ERROR listing project runners: HTTP {st} {proj_runners}", file=sys.stderr)
    sys.exit(1)
existing_by_desc = {r.get("description"): r for r in proj_runners if isinstance(r, dict)}

specs = [
    {"name": "mac-studio", "tags": ["mac-studio", "bare-metal", "apple-silicon", "gpu-bench", "proof-fleet"]},
    {"name": "proxmox", "tags": ["proxmox", "bare-metal", "linux", "proof-fleet"]},
    {"name": "kyle-desktop", "tags": ["kyle-desktop", "bare-metal", "linux", "proof-fleet"]},
    {"name": "macbook", "tags": ["macbook", "bare-metal", "apple-silicon", "proof-fleet"]},
]

runners: dict[str, str] = {}
runner_meta = []

for sp in specs:
    name = sp["name"]
    tags = sp["tags"]
    ex = existing_by_desc.get(name)
    if ex is not None and existing_tokens.get(name):
        st_u, upd = api(
            "PUT",
            f"/runners/{ex['id']}",
            {
                "description": name,
                "tag_list": tags,
                "run_untagged": False,
                "locked": True,
                "access_level": "not_protected",
            },
        )
        if st_u != 200:
            print(f"ERROR updating runner {name}: HTTP {st_u} {upd}", file=sys.stderr)
            sys.exit(1)
        runners[name] = existing_tokens[name]
        runner_meta.append({"id": ex["id"], "name": name, "tags": tags, "status": "reused_existing"})
    else:
        if ex is not None:
            api("DELETE", f"/runners/{ex['id']}")
        st_c, created = api(
            "POST",
            "/user/runners",
            {
                "runner_type": "project_type",
                "project_id": proj_id,
                "description": name,
                "tag_list": tags,
                "run_untagged": False,
                "locked": True,
                "access_level": "not_protected",
            },
        )
        if st_c not in (200, 201) or not isinstance(created, dict) or not created.get("token"):
            print(f"ERROR creating runner {name}: HTTP {st_c} {created}", file=sys.stderr)
            sys.exit(1)
        runners[name] = created["token"]
        runner_meta.append({"id": created["id"], "name": name, "tags": tags, "status": "created"})

tok_json_path.write_text(json.dumps(runners, indent=2) + "\n", encoding="utf-8")
os.chmod(tok_json_path, 0o600)

meta = {
    "project_id": proj_id,
    "project_path": proj["path_with_namespace"],
    "http_url": proj["http_url_to_repo"],
    "ssh_url": proj["ssh_url_to_repo"],
    "token_policy": "non_admin_project_scoped_maintainer_40_and_protected_masked_reporter_20",
    "gitlab_token_path": str(tok_file),
    "runner_tokens_path": str(tok_json_path),
    "runner_meta": runner_meta,
}
meta_path = cfg / "gitlab_project.json"
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
os.chmod(meta_path, 0o600)
print(json.dumps(meta, indent=2))
PY
