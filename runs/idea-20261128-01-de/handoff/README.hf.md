---
license: other
tags:
- rlvr
- grpo
private: true
---

# RLVR IDEA-20261128-01 D/E handoff files (private)

Frozen inputs, base weights and the formal D/E GRPO checkpoints of an interrupted run
(D = matched_p_shallow, E = matched_p_deep, seed 0, base pt-tree-mix-cf0.0035-s0).

- Code, docs and the one-click bootstrap: GitHub `xiaxiaoguang/RLVR`, branch
  `handoff/idea-20261128-01-de` (start with `HANDOFF.md` at the branch root).
- `MANIFEST.tsv`: every file with size and SHA256, and where `bootstrap.sh` places it.
- Layout: `formal/{D,E}/ckpt/step-*` (all formal checkpoints; D up to step-350, E up to
  step-300), `formal/{D,E}/rollouts.jsonl` (all rollouts logged before the stop, incl. steps
  after the last checkpoint), `datasets/` (frozen D/E training sets), `eval-tables/` (frozen
  E1-E4, probe, calib and meta), `tiny-data/` (two-problem smoke probe),
  `base/pt-tree-mix-cf0.0035-s0/` (base model), `records/formal-watchdog.jsonl`.
- Checkpoints contain weights only (no optimizer or RNG state); see HANDOFF.md "Resuming".
