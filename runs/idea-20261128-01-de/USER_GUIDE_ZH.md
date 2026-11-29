# D/E seed0 使用指南

**可以安排正式训练。** 请由调度器从项目根运行 `bash runs/idea-20261128-01-de/job.sh`，不要加 `SMOKE=1`，也不要再跑短测。短测已经占住唯一一次 smoke 声明。D 绑定 `GPU-ba89d087-bd51-f37d-d436-7b650fcb1cf9`，E 绑定 `GPU-b511889f-19f3-d5de-fdad-d3ef1f776278`。正式作业必须用这两张卡。调度掩码如果已经设置，不要扩大；未设置时，监督器才会在当时空闲的两张 GTX 1080 Ti 里按短测记录选中它们。空字符串掩码会藏起全部 GPU，和“未设置”不是一回事。

正式设置保持原样：基座 `pt-tree-mix-cf0.0035-s0`，seed0，fp32，每步 64 题、每题 8 个补全，各组 500 步、256,000 个 rollout。E1–E4 在 0 到 500 步之间每 50 步评测，probe 每 25 步，都含起止步。依据是 [输入清单里的日程](inputs.json)。

## 预算

共享额度 270,000 GPU 秒。短测已记 D 215 秒、E 280 秒，合计 495 秒，余额 **269,505** 秒。正式估时向上取整后需要 **266,418** 秒，`fits_cap=true`，差额 3,087 秒。这是两张卡的时间相加，墙钟大约是较慢的 E。点估计约 39.1 小时，D 约 34.9 小时。调度墙钟通知沿用本任务指定的 `max_hours=56.25`，它盖过点估计，但真正停机的是账本里的 GPU 秒，不是这条通知。[账本](accounting.json) · [估时](forecast.json)

3,087 秒的余量很紧。估时把两步训练的均值外推到 500 步，再加上同基座历史正式评测 75,884 秒（约 21.08 小时）和启动、保存、清理。两步的快慢端写在 `forecast.json` 的 `two_step_fast_slow_sensitivity_seconds`。把两组慢端分别向上取整再相加，仍低于余额，但那只是这两步的跨度，不是置信区间。补全长度和速度会随训练变化。历史评测来自旧题集，D/E 的正式评测成本还没有在这批题上测过。

## 短测在证明什么

两组都在真实 CUDA 上做了 2 步更新，fp32，Pascal 6.1，各 1,024 个 rollout。D 用时 214.78 秒，E 用时 279.96 秒，进程重叠 214.64 秒。监督器采到 101 次两卡同时归属，跨度 206.37 秒。清理后两组自己的 GPU 进程和无法归因的残留都是空的，退出码都是 0。[短测状态](smoke-status.json) · [验收](acceptance-full.log)

probe 只评了正式 probe 的前两题，步点是 0 和 2，所以短测的评测时间大约 1.3 秒，不能代表正式评测。

## 硬时限

每组由 `cutoff.py` 作为进程组组长启动，参数是 `--signal=TERM --kill-after=5s`。组长 PID 就是监督器记录的 PGID，短测里 D 为 1353930、E 为 1353931，与 CUDA 进程的进程组一致。宿主 `/usr/bin/timeout` 仍是 uutils 0.10.0，正式和短测都不调用它。

截止动作先发信号，再尝试写日志。日志写失败不会取消 TERM 或 KILL。解释器在退出时如果刷不完标准错误，会把退出码改成 120，所以守护用 `os._exit` 保留 137。监督器被停住、日志限制为 96 字节时，两组仍在截止后 5.137 秒清空。批评者的同一探针现在退出码为 0，见 [log-limit-replay.log](log-limit-replay.log)。修复前两组以 120 退出，7.01 秒后各剩两个后代。

普通 CPU 测试在监督器不发信号的情况下，同时看到两组各含忽略 SIGTERM 的后代；截止后 5.129 秒两组都已清空，退出码 137。正常退出码 0，外部中断也能清组。[CPU 收据](control-tests.json)

第一次短测回执曾因解析配置里的空 `git_commit` 占位被判失败。训练进程当时已经退出 0，GPU 时间按实测入账。随后只修正了占位字段的比较，没有第二次占用 GPU。启动时的运行器哈希留在短测状态的 `post_check_settlement.launch_runner`，现场副本是 [runner-at-smoke.json](runner-at-smoke.json)。旧的失败状态在 [smoke-status.before-settle.json](smoke-status.before-settle.json)。

## 复查

```bash
cd /home/lab_admin/workspace/RLVR
bash runs/idea-20261128-01-de/check-build.sh
```

完整验收应打印 `status=passed` 和 `formal_fits_cap=true`。输入、题序和原设置的说明仍在 [数据汇总](data-summary.json) 和 [复现说明](REPRO.md)。H1（E2）和 H2（E3 准确率与 step score）要等这组正式结果，step score 是首错之前的正确运算步数。

共享交接：`/work/users/lab_admin/shared/IDEA-20261128-01/HANDOFF.md`。
