# Instructions for oMLX (DSP41 / M5 Ultra Fork)

These rules bind every AI coding agent and human contributor working in this repository.

## Non-Negotiable PR / Merge Request Policy (6-Gate CI)

1. **Strictly ONE feature or change per Pull Request / Merge Request.**
   - **One PR/MR per Pillar.** NEVER bundle multiple Pillars, unrelated refactors, or opportunistic cleanups in the same MR.
   - If a task spans two Pillars or subsystems, split it into sequential or independent MRs with separate branches.
   - Automated Gate 3 (`agent_proof_review`) rejects multi-feature / multi-Pillar MRs automatically.
2. **ZERO model weights or large binaries in Git.**
   - Never commit `.safetensors` (except the 6 tiny upstream prefill contract fixtures explicitly allowlisted in `.gitignore`), `.gguf`, `.ggml`, `.bin`, `.pt`, `.pth`, `.omlx_v41_arena`, `*.metallib`, `*.so`, or `*.dylib`.
   - Never touch `.unbounded-pillars/` or any OS-immutable lockfile.
3. **Every MR must include comprehensive tests AND formal proofs.**
   - Unit tests covering every modified code path and edge case (asserting exact observable values — never weakened or skipped tests).
   - Lean 4 (`formal/lean/V41Formal/*.lean`), Z3 SMT (`formal/z3/*.smt2`), TLA+ (`formal/tla/*.tla`), or Lean-like static/ABI verifier coverage (`formal/audit_real_code.py`, `formal/silicon/*`) for every new or modified invariant, buffer stride, barrier, codec, or residency contract.
   - Proofs and tests must be **non-vacuous**: Gate 4 systematically reintroduces the original bug class and requires the modified proof/test to FAIL loudly.
4. **All 6 automated GitLab CI gates must pass before human review & merge:**
   - **Gate 1 (`unit_and_compile`)**: CPU unit tests, `py_compile`, C++20 `-Wall -Wextra -Werror`, and Cryptex Metal 4.1 `-std=metal4.1 -fmetal-math-mode=safe -Werror` checks.
   - **Gate 2 (`mac_studio_bench_kld`)**: Serialized M5 Ultra benchmark (wrapped in `/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh`) measuring per-component + total decode ms, prefill `tok/s` (`M=4096` & long-ctx), and forward/reverse KLD (`p50`, `p90`, `p99`, `p99.9` in nats & bits, `N >= 2,000` real tokens from `dsp41_regen_val500.jsonl`) against `ci/kld_thresholds.json` and target-branch baseline.
   - **Gate 3 (`agent_proof_review`)**: Fresh headless review subagent inspecting 100% of `git diff $CI_MERGE_REQUEST_DIFF_BASE_SHA..HEAD` for single-feature/single-Pillar scope, test coverage, and formal proof adequacy.
   - **Gate 4 (`mutation_proof_check`)**: Bug-reintroduction mutation verification on every modified `.lean`, `formal/audit_real_code.py`, `formal/silicon/*`, and `tests/*.py` file in an isolated temp directory (never dirtying the repo).
   - **Gate 5 (`distributed_fleet_proofs`)**: Dynamic child pipeline fanning out all Lean 4, Z3, TLA+, `audit_real_code.py`, silicon `-Werror`, and validation suites across all currently online bare-metal runners (`mac-studio`, `proxmox`, `kyle-desktop`, `macbook`) weighted by CPU core count.
   - **Gate 6 (`human_review_report`)**: Publishes `ci_merge_report.md` artifact on all MR pipelines and posts/updates the Merge Request note on GitLab (`/merge_requests/<iid>/notes`) when `GITLAB_API_TOKEN` is available on protected pipelines. `GITLAB_API_TOKEN` is a project-scoped **Reporter (`access_level=20`, scope `api`)** token provisioned with **`protected=True, masked=True, raw=True`** so it is never exposed to unprotected MR branches (Gate 5 uses zero-privilege Tailscale CLI / ping liveness discovery without needing a GitLab API token); Reporter (`access_level=20`) cannot push code, edit CI variables, trigger protected pipelines, or merge MRs. **Current mode (`CI_BYPASS_HUMAN_REVIEW=0`):** mandatory human review and approval are enabled by default (matching `.gitlab-ci.yml`), and `CI_BYPASS_HUMAN_REVIEW` remains strictly **`protected=True`**. Auto-merge runs ONLY when `CI_BYPASS_HUMAN_REVIEW=1` is explicitly enabled AND Gates 1–5 all pass AND a Maintainer token is present (otherwise Gate 6 fails closed).
5. **Agents NEVER bypass Gates 1–5, force-push protected branches, or disable CI/branch protection.**
6. **Hardware mutex rule on Mac Studio:** NEVER invoke GPU/model benchmarks directly on `mac-studio` outside `/Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh`. The `mac-studio` GitLab runner runs with `concurrency = 1`.

## Commands

- `make dev` installs the server, the web UI and the dev tools, then builds the native custom kernels. On a Mac without full Xcode, use `make dev-no-kernels`.
- `python -m pytest tests/test_<area>.py` runs the tests for the code you changed. Run those first, then `python -m pytest`. The default run skips tests marked `slow` and `integration`.
- `python3 ci/run_distributed_proofs.py --dry-run` previews dynamic child-pipeline sharding across online bare-metal fleet runners.
- `python3 formal/audit_real_code.py && python3 formal/audit_real_code.py --anticheat` runs real-code formal invariants and anti-cheat mutators.
- `bash formal/lean/verify_anticheat.sh` builds Lean 4, verifies `#print axioms`, and runs Lean mutation checks.
- `make web` rebuilds the web UI CSS and normalizes translation files after web UI edits.
- `make app` builds the macOS app after changes in `apps/omlx-mac/`.

## Layout

- `omlx/` is the server package (including `omlx/native/deepseek_v41_metal41/` Metal 4.1 / C++20 / Obj-C++ engine).
- `formal/` holds Lean 4 (`lean/`), Z3 (`z3/`), TLA+ (`tla/`), `audit_real_code.py`, and AGX3/silicon verifiers (`silicon/`).
- `ci/` holds the 6-gate GitLab CI pipeline scripts, fleet runner config, KLD thresholds, and bare-metal runner bootstrap scripts.
- `apps/omlx-web/` is the web UI. It reaches the server only through the admin API.
- `apps/omlx-mac/` is the SwiftUI app. It starts the server as a subprocess and uses the same admin API.
- `omlx/patches/` holds runtime patches for pinned mlx-lm and mlx-vlm.

> **Precedence note (DSP41 / M5 Ultra Fork):** Where generic upstream contributor rules below
> conflict with a locked Option 3B / Unbounded Pillars specification (e.g., aggressive hot-path
> kernel rewrites) or an explicit opt-in diagnostic/benchmark `OMLX_*` environment flag required
> by a locked Pillar or CI/experiment harness, the locked Pillar specification and explicit user
> directives take precedence.

## Before you write code

- Read the callers and the tests of the code you change before you edit it.
- Find the cause first. Fix the place where the behavior first goes wrong, not where the symptom shows.
- Do not ship a fix for a cause you have not confirmed.
- Make the smallest change that fixes the cause. Reuse existing code paths.
- Do not fix a bug by turning a feature off, skipping it for one model, or adding a switch that disables it.
- Do not fix a bug by tuning a constant unless you have confirmed that the constant is the cause.
- Do not add a setting, fallback, retry, or cooldown as extra defense around a fix.
- Do not add an `OMLX_*` environment variable that switches behavior. User-facing toggles belong in the settings UI.
- Do not rewrite a hot path for a small gain.
- Do not remove an existing recovery or fallback branch before reading the commit that added it.
- Do not mix unrelated cleanup into the change.

## Comments

- Do not add a comment that restates the code or explains your change. Keep comments for external constraints or invariants the code cannot check (1-2 lines).
- Do not write "do not remove" or "keep in sync" in a comment; enforce invariants with a test, assert, or formal rule.
- Do not mention the conversation, request, or review in code, names, or messages.
- Add docstrings only to public functions or classes.
- Use ASCII punctuation in comments and docstrings.

## Code

- Put imports at the top of the file. Optional dependencies go there inside `try` / `except ImportError`.
- Validate input at system boundaries only (API request, config file, CLI).
- Do not catch an exception to hide it. Write no `except: pass`.
- Do not use `# noqa`, `# type: ignore`, `cast`, or `Any` to silence a linter/type checker. Fix the line.
- Return early instead of nesting.
- Keep one rule or value in one place.
- Leave no `TODO`, `FIXME`, commented-out code, unused import, debug print, or scratch file in the diff.
- Do not reformat lines you did not change.

## Tests

- A bug fix gets one regression test that fails without the fix and passes with it.
- Put the test in the existing test file for that code when one already covers the module.
- Assert what a caller can observe, with the exact value. Do not assert only that something was set or was called.
- Do not skip, loosen, or delete an existing test to make your change pass. Do not add `sleep` or retries.

## Pull Request / Merge Request Text

Start the description from `.github/pull_request_template.md` and keep its headings.

- The first section, `TL;DR`, belongs to the human user. Never write, draft, or edit it on the user's behalf.
- Under `Validation`, include what was run, with the host, model, and exact table of numbers (Gate 2 writes these automatically to `ci_merge_report.md`).
- State clearly the **single Pillar / single feature** changed by the MR.
