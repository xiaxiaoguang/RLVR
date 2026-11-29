# IDEA-20261128-01 D/E transfer

**Run the CPU acceptance on the destination first.** D continues from `step-350` and E from
`step-300`. These checkpoints support a warm restart. The default cap of **79,081 GPU seconds**
blocks the launch before GPU enumeration. The GTX 1080 Ti forecast is **93,350 GPU seconds**,
a shortfall of **14,269**. The PI decides the destination budget. This idea remains open.

## Download and verify

- Git branch `handoff/idea-20261128-01-de` on `git@github.com:xiaxiaoguang/RLVR.git`.
  The original training code is `9812e43c8e6ae69969b6790948070c08238a1367` from `ext-d4h`.
  The branch adds the D/E dataset specs, run code, small logs and receipts, resume entry and this guide.
- Private Hugging Face model repository `EMLight2/rlvr-idea-20261128-01-de` at
  `a1a063031c55669d9b00bc3f3b550479866a3905`. The `MANIFEST.tsv` lists 96 assets totaling
  4,892,979,095 bytes, with paths, sizes and SHA256 hashes. The repository also contains the
  manifest, `README.md` and `.gitattributes`. Assets include the formal checkpoints and rollouts,
  frozen D/E datasets and evaluation tables, `tiny-data`, the base `pt-tree-mix-cf0.0035-s0`
  and the formal watchdog log. Smoke checkpoints stay on the original host.

Use a Git SSH login with repository access and a Hugging Face login with read access
(`hf auth whoami`, or `hf auth login` if needed). If moving `HF_HOME` away from an existing login,
preserve its `HF_TOKEN_PATH`. Choose filesystem roots with room for the downloads, environment,
CPU fixtures and resumed checkpoints. Run the following in Bash with Git, uv and sha256sum available.

```bash
export RLVR_ROOT="$PWD/RLVR"
export DATA_ROOT=/path/to/disk/rlvr-data ENV_ROOT=/path/to/disk/envs
git clone --branch handoff/idea-20261128-01-de --single-branch \
  git@github.com:xiaxiaoguang/RLVR.git "$RLVR_ROOT"
handoff="$RLVR_ROOT/runs/idea-20261128-01-de/handoff"
CUDA_VISIBLE_DEVICES="" bash "$handoff/bootstrap.sh" --until verify
CUDA_VISIBLE_DEVICES="" HF_PYTHON="$ENV_ROOT/RLVR-rl1080/.venv/bin/python" \
  bash "$handoff/verify-remote.sh"
```

A copy of `bootstrap.sh` from the branch can also perform the initial clone. It runs
`clone → download → env → place → verify → resume`. `--until verify` ends after the CPU checks.
`--from` and `--only` allow restarting a setup stage. Use a stable copy of the launcher for the entire
invocation. `HF_REVISION` selects the pinned download. `place` symlinks from `DATA_ROOT/hf` into
the clone and renders `handoff/rendered/resume-{D,E}.yaml` with four path changes to the original
configs. The verifier checks asset hashes, original input identities, prompt order, eval schedules,
checkpoint tensors, both CPU preflights, stop records and the CPU training test. Read
`handoff/verify/verify.json` and `handoff/verify/env.json` under `runs/idea-20261128-01-de/`.
The live verifier checks the Git branch and hashes the HF manifest assets against a single live HF
revision. Match its Git SHA to `git -C "$RLVR_ROOT" rev-parse HEAD`.

The `RLVR-rl1080` project lives in `ENV_ROOT/RLVR-rl1080` and uses the committed
`runs/idea-20261128-01-de/handoff/env/uv.lock` with `uv sync --frozen`. Its SHA256 is
`da9cbed8ab7ca6484c55505bdb4b4d7700efcc328330f823246870bc87f292b9`.
It pins Python 3.11.18 through `.python-version` and PyTorch 2.8.0+cu126 through the lock, with
CUDA runtime 12.6. The original lab lock is `/work/users/lab_admin/envs/RLVR-rl1080/uv.lock`.
`UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` can point to shared storage. Keep model, HF and
environment files on the data disk.

## Original stop and ledger

The host sent SIGTERM on 2026-11-29 at 22:28:37 UTC. Both workers exited 143 and cleanup was
verified. The branch's `runs/idea-20261128-01-de/handoff/stop-state.json` is derived from the
original logs, rollouts and checkpoint directories. See the run's `REPRO.md` for the lab paths.

| Verified state | D, matched_p_shallow | E, matched_p_deep |
|---|---|---|
| Last trained step | 375 | 327 |
| Last sampled step | 375 | 328, sampled only |
| Latest checkpoint | `formal/D/.../ckpt/step-350` | `formal/E/.../ckpt/step-300` |
| Last complete E1–E4 evaluations | 350 | 300 |
| Last complete probe | 350 | 325 |
| Formal GPU seconds charged | 95,212 | 95,212 |

D's in-progress step-375 probe reached 416 of 575 prompts and has no complete eval record.
There are seven formal checkpoints for D and six for E. `MANIFEST.tsv` gives their original
`source_path` and their placement under the destination checkout in `dest_relpath`.

`runs/idea-20261128-01-de/accounting.json` records smoke charges of 215 seconds for D and 280 for E,
plus the formal charges above. Total use was **190,919 of 270,000 GPU seconds**, leaving **79,081**.
GPU seconds are summed across cards. The 3,087 seconds in the startup forecast were the estimated
headroom at launch. The stopped ledger supplies the balance.

## Resume on the destination

The original checkpoints contain model weights, configuration and tokenizer files.
`scripts/grpo.py` initializes the policy from those weights and the KL reference from the frozen
base. It continues at step 351 for D and step 301 for E, reconstructs the original learning-rate
schedule, fast-forwards the seed0 shuffle and replays the sampler's per-prompt reward estimates
(`p_online`) and seen counters from the rollouts. The first resumed updates use the scheduled
learning rate of `1e-5`. AdamW moments and internal step counts start fresh. The torch generation
RNG is reseeded with `1000 * seed + checkpoint_step`. The uncheckpointed steps repeat with
the same prompts and new completions. Account for the optimizer restart at different steps
when comparing the arms.

New checkpoints also carry `trainer_state.pt` with optimizer, scheduler, sampler and torch
CPU/CUDA RNG state. For a later interruption with complete stateful checkpoints in both arms,
choose fresh `RESUME_NAME` and set `RESUME_SOURCE` to the earlier run name, with the saved
`D_RESUME_STEP` and `E_RESUME_STEP`. The tiny CPU test compares an uninterrupted run,
a stateful continuation and a weights-only restart. It checks final weights and metrics for the
stateful case and the schedule, prompts and learning rate for both cases. CUDA continuation,
device-specific nondeterminism and actual timings still require verification on the destination.

The production configuration uses two idle GTX 1080 Ti cards (Pascal sm_61), one per arm,
with a driver supporting the locked CUDA runtime. Use the original fp32 settings, the 768-token
limit, and B64/G8 (64 prompts and eight samples per prompt). Preserve the scheduler mask.
For a restricted allocation, use GPU UUIDs or numeric IDs with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
An empty `CUDA_VISIBLE_DEVICES` disables all GPUs. The launcher checks the mask and uses the
original per-arm cutoff guard. Its fresh ledger and outputs use `RESUME_NAME`. A timeout or
interruption can leave the latest partial step outside a complete checkpoint.

From the most recent formal checkpoints, `forecast-resume.json` estimates 36,951 GPU seconds
for D and 56,399 for E. The slower-window estimate is 94,323 GPU seconds for the pair.
Both estimates come from the original 1080 Ti training and evaluation timings plus allowances
for startup, saves and cleanup. Destination timings and checkpoint write costs can vary.
Preview the forecast with CUDA hidden. Submit the second command to the destination scheduler
only after the PI sets the cap and approves the allocation.

```bash
CUDA_VISIBLE_DEVICES="" uv run --project "$ENV_ROOT/RLVR-rl1080" --frozen --offline --no-sync \
  python "$handoff/resume.py" forecast
GPU_CAP_SECONDS="${PI_APPROVED_GPU_SECONDS:?Set the cap approved by the PI}" \
  bash "$handoff/bootstrap.sh" --only resume
```

New small outputs go to `runs/idea-20261128-01-de/<RESUME_NAME>/{D,E}/`, with checkpoints
and rollouts under `DATA_ROOT/runs/idea-20261128-01-de/<RESUME_NAME>/{D,E}/`.
Read `<RESUME_NAME>-accounting.json` and each arm's `training.json`. Preserve the original records.
For analysis, splice per arm at the checkpoint step N. Take original rows through N and resumed
rows after N for metrics, rollouts, evals and sampled prompts. The original D 351–375 and E 301–327
records, including E's old step-325 probe, come from the superseded trajectories.

## Completion criteria and task order

1. Complete D (depth 2, group L, p≈0.5) and E (depth 4, group H, p≈0.5) at seed0 on
   `pt-tree-mix-cf0.0035-s0`. Each arm targets 500 GRPO steps and 256,000 rollouts. Keep E1–E4
   every 50 steps and the probe every 25 steps, including the original step 0 and final 500.
   Verify continuous step logs, frozen prompt and eval identities, final checkpoint reload and the new ledger.
2. Compare the spliced D/E records offline. E2 supplies the D/E contrast for H1. E3 accuracy and
   step score (correct steps before the first error) supply the contrast for H2. Apply the design
   in `docs/design.md#L846-L852`. Its threshold is twice the phase-0 seed standard deviation and
   the full H1 also refers to B or C. Report observed differences for the first seed0 pair.
3. Give the PI those differences and ask whether to add seed1/2.
4. Prepare the final handoff and closure review for the PI.

The original lab receipts and reproduction commands are under
`/data/users/lab_admin/migration/RLVR/handoff-e2e/final/REPRO.md`. The earlier bootstrap log at
`/data/users/lab_admin/migration/RLVR/handoff-e2e/e2e-bootstrap.log` recorded a passing CPU subtest,
then a Bash syntax error and exit 2. Use the final receipt with its Git SHA and whole-command exit
to establish transfer status. The original shared guide is preserved at
`/work/users/lab_admin/shared/IDEA-20261128-01/HANDOFF.before-transfer.md`.
