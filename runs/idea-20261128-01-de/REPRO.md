# D/E seed0 复现

**正式作业可以交给调度器。** 在项目根执行 `bash runs/idea-20261128-01-de/job.sh`，不要设置 `SMOKE=1`。这会跑 seed0、fp32、B64/G8、各组 500 步、256,000 个 rollout 的原 GRPO。E1–E4 每 50 步、probe 每 25 步，含起止步，日程在 [inputs.json](inputs.json)。D 必须仍是 `GPU-ba89d087-bd51-f37d-d436-7b650fcb1cf9`，E 必须仍是 `GPU-b511889f-19f3-d5de-fdad-d3ef1f776278`。已有调度掩码时不要扩大；掩码未设置时，监督器只在空闲的两张 GTX 1080 Ti 中按这次短测的 UUID 绑定。不要把 `CUDA_VISIBLE_DEVICES` 设成空字符串，那会藏起所有卡。

短测已通过并入账。共享额度 270,000 GPU 秒，已用 495，余额 269,505。正式需要 266,418，`fits_cap=true`，余量 3,087 GPU 秒。余量是两卡相加，墙钟看较慢的一组。点估计 D 125,796 秒、E 140,621 秒。调度通知用 `max_hours=56.25`；账本截止才是硬限制。[账本](accounting.json) · [估时](forecast.json) · [验收](acceptance-full.log)

## 环境、代码和输入

主 checkout 是 `852762e052878527553b343fe57d7d4952a44d41`。训练代码在隔离工作树 `9812e43c8e6ae69969b6790948070c08238a1367`，树对象 `2613b7d5f27a17a3fc0a7801e97dc11e6d12626f`。工作树里未跟踪的只有 `configs/datasets/de-cf0.0035/`。环境 `RLVR-rl1080`，锁文件 `/work/users/lab_admin/envs/RLVR-rl1080/uv.lock`，固定 SHA256 `da9cbed8ab7ca6484c55505bdb4b4d7700efcc328330f823246870bc87f292b9`。命令都带 `uv run --project "$uv_project" --frozen --offline --no-sync`。

守护入口是 [cutoff.py](cutoff.py)，SHA256 `ead222c05ce169276635a6fcdb9595b4b06fff3425dc1c8d5dbf19bde8fe3ac2`。它由冻结环境的 Python 以新会话启动，PID 即 PGID。截止时先向其他成员发信号，日志写入失败只被忽略；进程结束使用 `os._exit`，避免标准错误刷新失败把退出码改成 120。数据种子和训练种子都是 0。题集、题序、基座和 `inputs.json` 这次没有改。大文件在 `/data/users/lab_admin/migration/RLVR/runs/idea-20261128-01-de/`。短测权重 D、E 各 649M，合计约 1.3G；数据集 1.1M，两题 probe 16K。

当前运行器清单是 [runner.json](runner.json)，SHA256 `bb1d7eedb102d1b271a6b2ae2dd070bf8979a490c0a62d9739e1e2c15212b013`。短测进程启动时的清单副本是 [runner-at-smoke.json](runner-at-smoke.json)，SHA256 `69428244cf0c44be9427f8d00cd73c8d8c81887705454aa8a17677ec05e3e985`。换成本地守护之前的清单是 [runner-before-cutoff.json](runner-before-cutoff.json)。日志修复前、短测结算后的清单是 [runner-before-logfix.json](runner-before-logfix.json)，SHA256 `0fcaa9be4e1da38084508b45d97a38703dd0a32abe9eae30a9f9fe88d29266a2`。正式作业会加载当前 `cutoff.py`。已经完成的短测没有重跑。

## 复查

```bash
cd /home/lab_admin/workspace/RLVR
bash runs/idea-20261128-01-de/check-build.sh --inputs-only
bash runs/idea-20261128-01-de/check-build.sh
jq '{charged_gpu_seconds, remaining_gpu_seconds, smoke: .attempts.smoke.state}' runs/idea-20261128-01-de/accounting.json
jq '{fits_cap, required_formal_gpu_seconds, remaining_after_smokes_seconds, gap_to_cap_seconds}' runs/idea-20261128-01-de/forecast.json
```

最近一次完整验收写在 [acceptance-full.log](acceptance-full.log)，退出码 0，`formal_fits_cap=true`。更早的失败验收仍留在 [acceptance.log](acceptance.log)。

## CPU 硬截止

宿主 `/usr/bin/timeout` 是 uutils 0.10.0，见 [cutoff-context.log](cutoff-context.log)。它没能在观察窗口内清掉进程组：[control-attempt1.log](control-attempt1.log)、[control-attempt2.log](control-attempt2.log)。

现在的启动行在 [control.py](control.py#L167)。信号在写日志之前发出，见 [cutoff.py](cutoff.py#L167-L174)。普通 CPU 测试里两组退出码都是 137，截止后 5.129 秒组内已空。另一项测试把监督器停在 `T` 状态，并把日志文件大小限制设为 96 字节：两组日志都被截断，退出码仍是 137，截止后 5.137 秒后代已空。批评者的原探针复跑结果在 [log-limit-replay.log](log-limit-replay.log)，`whole_group_stopped=true`。旧的失败现场仍是批评目录里的 `log-error.log`：当时两个守护以 120 退出，7.01 秒后每组还有两个后代。[收据](control-tests.json) · [修复前收据](control-tests.before-logfix.json)

`control-tests.json` 用独占创建模式 `x` 写入。文件已存在时，原命令会以 `FileExistsError` 退出，不会覆盖旧收据。要保留旧收据并生成新收据，先复制再删除目标文件：

```bash
cd /home/lab_admin/workspace/RLVR
run=runs/idea-20261128-01-de
source "$run/env.sh" read-only
export CUDA_VISIBLE_DEVICES=
stamp=$(date -u +%Y%m%dT%H%M%SZ)
if [[ -e "$run_dir/control-tests.json" ]]; then
  cp -a "$run_dir/control-tests.json" "$run_dir/control-tests.$stamp.json"
  rm "$run_dir/control-tests.json"
fi
uv run --project "$uv_project" --frozen --offline --no-sync python "$run_dir/test-control.py"
bash "$run/check-build.sh" --cpu-only
```

改了 `cutoff.py` 或账本逻辑后，还要先运行 `python "$run_dir/freeze.py"`，并让短测状态里的 `runner` 指向新的 `runner.json`。本次没有为这个修复重跑 GPU。

## 已经完成的短测

短测只跑了这一次。当时两张 1080 Ti 利用率都是 0，没有计算进程，根分区剩余约 52G，`/data` 剩余约 3.3T，掩码未设置。

```bash
cd /home/lab_admin/workspace/RLVR
unset CUDA_VISIBLE_DEVICES
SMOKE=1 bash runs/idea-20261128-01-de/job.sh
```

D 用时 214.777 秒，记 215 秒；E 用时 279.963 秒，记 280 秒。清理标志为真，残留 PID 为空。每步 rollout/update 秒数在 [forecast.json](forecast.json)。D 的两步训练大约 99.71 秒/步，E 大约 129.35 秒/步。

训练进程退出后，回执比较把解析配置里的空 `git_commit` 和训练脚本写入的真实提交算成不一致。现场在 [smoke-status.before-settle.json](smoke-status.before-settle.json) 和 [accounting.before-settle.json](accounting.before-settle.json)。修正只去掉这个已单独对照 `HEAD` 的占位字段，见 [receipts.py](receipts.py#L67-L70)。没有重新占用 GPU。结算说明在 `smoke-status.json` 的 `post_check_settlement`。

估时用各组两步均值乘 500，加上历史评测 75,884.018 秒、历史训练残差、短测残差和 30 秒关机余量。两步快慢端是敏感性，不是区间估计。短测 probe 只有两题。

## 正式命令

确认验收仍是 `formal_fits_cap=true` 之后，由调度器执行：

```bash
cd /home/lab_admin/workspace/RLVR
bash runs/idea-20261128-01-de/job.sh
```

`job.sh` 自己加载 [env.sh](env.sh)。监督器会拒绝第二次 smoke，也会拒绝在清理未证实时开工。SIGKILL 或断电之后不要手工改账。

共享交接：`/work/users/lab_admin/shared/IDEA-20261128-01/HANDOFF.md`。使用说明：[USER_GUIDE_ZH.md](USER_GUIDE_ZH.md)。

## Stop state (2026-11-29)

The PI stopped the formal run for transfer to another machine. Use the branch-root `HANDOFF.md`
to verify and resume the seed0 pair. The launch commands above describe the original run.

- Lab job `20261128-190817-idea-20261128-01-de-9ff904a5de23` started at 2026-11-28 20:01:34 UTC.
  The host sent SIGTERM at 2026-11-29 22:28:37 UTC. Both workers exited 143. The settled
  [accounting.json](accounting.json) records verified cleanup.
- D trained through step 375. The latest checkpoint is `formal/D/ckpt/step-350` in the transfer
  manifest. The last complete E1–E4 and probe evals were at step 350. At shutdown the
  step-375 probe had processed 416 of 575 prompts.
- E trained through step 327 and sampled step 328. The latest checkpoint is
  `formal/E/ckpt/step-300` in the manifest. The last complete E1–E4 evals were at step 300
  and the last complete probe was at 325.
- Smoke charges were D 215 and E 280 GPU seconds. The formal charges were D 95,212 and E 95,212.
  Total use was 190,919 of 270,000 GPU seconds, leaving 79,081. The 3,087 seconds in
  [forecast.json](forecast.json) were the predicted headroom at launch.
- Source checkpoint and rollout directories are under
  `/data/users/lab_admin/migration/RLVR/runs/idea-20261128-01-de/formal/{D,E}/`.
  The manifest identifies individual paths, sizes, SHA256 hashes and destination paths.
  The original environment is `RLVR-rl1080` with lock `/work/users/lab_admin/envs/RLVR-rl1080/uv.lock`.
- Use Git branch `handoff/idea-20261128-01-de` and private HF repository
  `EMLight2/rlvr-idea-20261128-01-de`. The weights-only checkpoints require a warm restart
  with fresh AdamW moments and a reseeded generation RNG. The continuation replays prompt
  order and sampler counters and advances the learning-rate schedule. Write to a new run
  directory and splice original and resumed logs at each checkpoint step. Finishing from
  D 350 and E 300 is forecast to take 93,350 GPU seconds on GTX 1080 Ti, 14,269 above the
  default cap. The launcher refuses under that cap. The PI decides the destination budget.
- On the original host, the branch checkout is under `runs/idea-20261128-01-de/handoff-branch/`.
  Its root `HANDOFF.md` is mirrored at `/work/users/lab_admin/shared/IDEA-20261128-01/HANDOFF.md`.
  The branch's `runs/idea-20261128-01-de/handoff/stop-state.json` gives the per-arm checks.
  See `/data/users/lab_admin/migration/RLVR/handoff-e2e/final/REPRO.md` for the isolated CPU run
  and live remote checks.
