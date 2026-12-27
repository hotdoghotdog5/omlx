# oMLX DSP41 GitLab CI & Bare-Metal Proof Fleet

Self-hosted GitLab CE: `https://gitlab.example.internal` (VM 130 `gitlab-ci` on `proxmox`, Tailscale `100.64.0.10`).

## Bare-Metal Fleet (NO Docker)

| Host | OS / Arch | CPU | Weight | Runner Tags | Notes |
|------|-----------|-----|-------:|-------------|-------|
| `mac-studio` | macOS arm64 | Apple M5 Ultra, 36C (80-core GPU) | 36 | `mac-studio,bare-metal,apple-silicon,gpu-bench,proof-fleet` | `concurrency = 1`; Gate 2 wrapped in `/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh` |
| `proxmox` | Linux x86_64 | Ryzen 9 5900XT, 16C/32T (32 CPUs) | 32 | `proxmox,bare-metal,linux,proof-fleet` | Unprivileged `gitlab-runner` user with home `/data/gitlab-runner` |
| `kyle-desktop` | WSL2 Ubuntu x86_64 | Ryzen 9 5900XT (`processors=20`) | 20 | `kyle-desktop,bare-metal,linux,proof-fleet` | Running inside WSL2 Ubuntu alongside live services (do not disturb) |
| `macbook` | macOS arm64 | Apple M5 Pro, 18C | 18 | `macbook,bare-metal,apple-silicon,proof-fleet` | Mobile laptop; offline graceful skip in Gate 5 |

## 6-Gate Merge Request Pipeline

1. **Gate 1 (`unit_and_compile`)** — `ci/gate1_unit_compile.py` (weight-free diff check, `py_compile`, C++20 `-Wall -Wextra -Werror`, Cryptex Metal 4.1 `-std=metal4.1 -fmetal-math-mode=safe -Werror`, CPU unit tests)
2. **Gate 2 (`mac_studio_bench_kld`)** — `ci/gate2_bench_kld.py` + `ci/kld_thresholds.json` + `ci/baseline_metrics.json` (serialized on `mac-studio` via `run_exclusive.sh`; per-component + total decode ms, prefill `tok/s`, forward & reverse KL `p50/p90/p99/p99.9` in nats & bits on `N >= 2,000` tokens from `dsp41_regen_val500.jsonl`)
3. **Gate 3 (`agent_proof_review`)** — `ci/agent_mr_review.py` (enforces `AGENTS.md` single-feature / single-Pillar scope, unit tests, Lean/Lean-like proofs; invokes `agy --model gemini-helium-high` or `CI_REVIEW_AGENT_CMD`)
4. **Gate 4 (`mutation_proof_check`)** — `ci/verify_proof_mutations.py` (isolated temp-dir bug-reintroduction mutators across modified `.lean`, `formal/audit_real_code.py`, `formal/silicon/*`, `.smt2`, and `tests/*.py`)
5. **Gate 5 (`distributed_fleet_proofs`)** — `ci/run_distributed_proofs.py` (queries GitLab Runners API for online hosts, weights jobs by CPU cores, triggers `generated-proof-pipeline.yml` dynamic child pipeline)
6. **Gate 6 (`human_review_report`)** — `ci/generate_merge_report.py` (emits `ci_merge_report.md` artifact and posts/updates MR note via GitLab API)

## KLD Threshold Calibration Note

Thresholds in `ci/kld_thresholds.json` are locked under Option A (`locked_option_a_research_backed`): `p50 <= 0.001 nats`, `p90 <= 0.005 nats`, `p99 <= 0.02 nats`, `p99.9 <= 0.05 nats`, `argmax_match_pct >= 98.5%` (symmetric forward and reverse KL), anchored to peer-reviewed KLD/quantization literature and llama.cpp Q8_0 reference bands cited inside `ci/kld_thresholds.json`.

## One-Command Bootstrap (after GitLab provisioning)

1. Provision project `dsp41/omlx`, scoped PAT, and 4 runner tokens:
   `bash ci/provision_gitlab_project_and_runners.sh`
2. Push weight-free repo and protect `main` + `dsp41/v0.8.5-custom`:
   ```bash
   git remote add gitlab https://oauth2:$(cat ~/.config/omlx-ci/gitlab_token)@gitlab.example.internal/dsp41/omlx.git
   git push gitlab dsp41/v0.8.5-custom:main
   git push gitlab dsp41/v0.8.5-custom:dsp41/v0.8.5-custom
   git push gitlab ci-gitlab-fleet:ci-gitlab-fleet
   ```
3. Enroll each bare-metal runner (using its token from `~/.config/omlx-ci/runner_tokens.json`):
   - `mac-studio`: `bash ci/bootstrap_runner_macos.sh --name mac-studio --tags mac-studio,bare-metal,apple-silicon,gpu-bench,proof-fleet --token <tok>`
   - `macbook`: `bash ci/bootstrap_runner_macos.sh --name macbook --tags macbook,bare-metal,apple-silicon,proof-fleet --token <tok>`
   - `proxmox`: `sudo bash ci/bootstrap_runner_linux.sh --name proxmox --tags proxmox,bare-metal,linux,proof-fleet --home /data/gitlab-runner --token <tok>`
   - `kyle-desktop` (WSL2): `sudo bash ci/bootstrap_runner_linux.sh --name kyle-desktop --tags kyle-desktop,bare-metal,linux,proof-fleet --token <tok>`
