# Grid of depth and pass rate: does depth or pass rate decide what a problem teaches?

GRPO on `pt-tree-mix-cf0.0035-s0` with six training sets. Each set has one training depth (2 or 4, function group H) and one band of the first pass-rate label p (low, mid, high). The first question: at the same p, does a problem of depth 4 teach as much as a problem of depth 2 (H1 of `docs/design.md`)? The second question: what does each depth do to the skill at the other depths (H2)? Each arm has 5 seeds and 100 steps, so there are 30 runs.

The experiment repairs the first D-vs-E runs ([`experiments/d-vs-e/`](../d-vs-e/README.md)). Their sets of 500 problems were learned by heart in about 100 steps. Step 0 below measures how much of their gain was real. The sampler comparison A against C ran on the same machine with the same tests: [`experiments/sampler-ac/`](../sampler-ac/README.md).

## Files

| Path | What it is |
| --- | --- |
| `run/step0.sh` | Step 0: the base model and the 15 old D-vs-E checkpoints answer new and training problems of the old sets, 8 answers each (`scripts/score_files.py`). |
| `run/timing_4090.sh` | A 10-step timing run of the longest arm, the test for a rented machine. |
| `run/queue_grid_seeds01234.txt` | The 30 runs, one line `<seed> <dataset stem>` each, for `scripts/queue_runs.sh`. |
| `run/eval_d34.sh` | Scores the base model and every final checkpoint of the grid and of A and C on the larger tests D3 and D4. |
| `analysis/step0_analysis.py` | Step 0: the rise on new problems against the rise on training problems. |
| `analysis/grid_analysis.py` | The measures M1 to M5 and the rule for "better" (its header defines both). |
| `analysis/d34_analysis.py` | The grid and A/C on E2 pooled with D3 and D4 (tests added after the results were seen). |
| `analysis/z*.py` | Read the runs and write the CSV files of the figures in [`figures/depth-passrate-grid/`](../../figures/depth-passrate-grid/README.md). |
| `analysis/plot_figures.py` | Draws every figure (PNG and PDF) from those CSV files. It needs no runs. |

Shared helpers (arm names, tests, the rule for "better", plot style): `rlvr/analysis.py`. The data scripts stay in `scripts/`, because `data/tree-v1/_provenance.md` and the runs' `run_config.yaml` name them there: `make_grid_sets.py`, `make_depth5_set.py`, `make_step0_files.py`, `score_files.py`. The run settings are `configs/rl/grid.yaml`.

## Commands, in order (from the repo root)

```bash
M=pt-tree-mix-cf0.0035-s0; C=checkpoints/tree-v1/$M
# 1. data (CPU): the six grid sets and the cell test, the depth-5 test D5, the step-0 files
#    (each script writes to a new folder; data/tree-v1/_provenance.md says where each file goes)
python scripts/make_grid_sets.py --out <new folder>
python scripts/make_depth5_set.py --out <new folder>
python scripts/make_step0_files.py --out <new folder>
# 2. on the rented machine, in /root/RLVR, with .git, the base checkpoint and the data copied there
bash scripts/remote_setup.sh                      # environment, SHA256 of the copies, preflight; prints SETUP_OK
bash experiments/depth-passrate-grid/run/timing_4090.sh
bash experiments/depth-passrate-grid/run/step0.sh # needs the 15 checkpoints of the 150-step D-vs-E runs
bash scripts/queue_runs.sh grid 4 experiments/depth-passrate-grid/run/queue_grid_seeds01234.txt rl.gen_batch_size=32
bash experiments/depth-passrate-grid/run/eval_d34.sh   # after the A/C runs, with D3 and D4 copied there
# 3. analysis, on a machine with the run folders in runs/tree-v1/
#    (to download them: section "Experiments and figures" of the repo README)
.venv/bin/python experiments/depth-passrate-grid/analysis/step0_analysis.py
.venv/bin/python experiments/depth-passrate-grid/analysis/grid_analysis.py --out <new folder>
.venv/bin/python experiments/depth-passrate-grid/analysis/d34_analysis.py --out <new folder>
# 4. the numbers of the figures (each script writes the CSV files of its figure)
for z in experiments/depth-passrate-grid/analysis/z*.py; do .venv/bin/python "$z"; done
# 5. the figures: PNG and PDF from the CSV files (no runs needed)
.venv/bin/python experiments/depth-passrate-grid/analysis/plot_figures.py
```

`runs/` is not in git, and neither are the PNG and PDF files. The CSV files are, so the team can draw the figures with step 5 without the runs.
