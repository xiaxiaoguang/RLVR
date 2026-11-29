"""Run the original GRPO entry point, recording observations at its existing boundaries."""
import argparse
import hashlib
import os
from pathlib import Path
import time

from common import (
    ARMS, BASE, BULK, CODE, HEAD, RUN, append_json, config_path, file_id, imports_receipt,
    need, order_path, read_jsonl, trainer, write_json,
)
from control import gpu_snapshot, require_idle


def parameter_digest(model):
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "formal"])
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("uuid")
    args = ap.parse_args()
    started = time.monotonic()
    mode, arm, uuid = args.mode, args.arm, args.uuid
    need(Path.cwd() == CODE and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "wrong GPU mask or working tree")
    need(uuid.startswith("GPU-"), "worker requires a full CUDA UUID")
    grpo = trainer()
    import torch
    from rlvr.config import task_and_splits

    torch.set_num_threads(1)
    need(not torch.cuda.is_initialized(), "CUDA initialized before worker UUID guard")
    before_cuda = gpu_snapshot()
    require_idle(before_cuda, {arm: uuid})
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1, "assigned Pascal CUDA device unavailable")
    prop = torch.cuda.get_device_properties(0)
    uuid_actual = str(getattr(prop, "uuid", uuid))
    if uuid_actual != uuid:
        need(f"GPU-{uuid_actual}" == uuid, f"CUDA UUID mismatch: {uuid_actual} != {uuid}")
    need((prop.major, prop.minor) == (6, 1) and prop.name == "NVIDIA GeForce GTX 1080 Ti",
         f"wrong CUDA device: {prop}")

    raw = config_path(mode, arm)
    cfg = grpo.rl_config(str(raw), [])
    steps = cfg["rl"]["steps"]
    run_dir = Path(cfg["paths"]["runs"]) / grpo.run_name_for(cfg)
    arm_dir = run_dir.parent
    data_dir = BULK / mode / arm
    arm_dir.mkdir(parents=True, exist_ok=False)
    data_dir.mkdir(parents=True, exist_ok=False)
    run_dir.mkdir()
    (data_dir / "ckpt").mkdir()
    (data_dir / "rollouts.jsonl").touch(exist_ok=False)
    (run_dir / "ckpt").symlink_to(data_dir / "ckpt", target_is_directory=True)
    (run_dir / "rollouts.jsonl").symlink_to(data_dir / "rollouts.jsonl")
    write_json(arm_dir / "paths.json", {"config": str(raw), "run_dir": str(run_dir), "bulk": str(data_dir)})
    write_json(arm_dir / "imports.json", {
        **imports_receipt(), "torch": {"version": str(torch.__version__), "path": torch.__file__},
        "worker": {"path": __file__, **file_id(__file__)},
    })
    write_json(arm_dir / "device.json", {
        "host": os.uname().nodename, "pid": os.getpid(), "pgid": os.getpgrp(), "arm": arm,
        "cuda_visible_devices": uuid, "device_count": torch.cuda.device_count(),
        "driver_uuid": str(prop.uuid) if hasattr(prop, "uuid") else None,
        "gpu": prop.name, "capability": [prop.major, prop.minor], "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda, "pre_cuda_nvml": before_cuda,
    })

    expected = list(read_jsonl(order_path(arm)))
    pool = [row["pid"] for row in read_jsonl(cfg["data"]["dataset"])]
    models, initial = [], []
    observed = {"sampling_steps": 0, "optimizer_steps": 0}
    original_load, original_sampler, original_adamw = grpo.load_model, grpo.ProblemSampler, torch.optim.AdamW
    original_eval = grpo.greedy_eval

    def load(path, device):
        model, tok = original_load(path, device)
        need(Path(path) == BASE and all(p.is_cuda and p.dtype == torch.float32 for p in model.parameters()),
             "expected the frozen base and CUDA fp32 parameters")
        models.append(model)
        initial.append(parameter_digest(model))
        return model, tok

    class ObservedSampler(original_sampler):
        def sample(self, b):
            indices = super().sample(b)
            count = observed["sampling_steps"]
            sample = {"step": count + 1, "pids": [pool[k] for k in indices]}
            need(sample == expected[count], f"{arm} sampler sequence mismatch at step {count + 1}")
            append_json(arm_dir / "sampled-pids.jsonl", sample)
            observed["sampling_steps"] += 1
            return indices

    class ObservedAdamW(original_adamw):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            if mode == "smoke":
                self.register_step_pre_hook(self.observe_gradients)
            self.register_step_post_hook(self.observe_update)

        def observe_gradients(self, opt, args, kwargs):
            grads = [p.grad for group in self.param_groups for p in group["params"] if p.grad is not None]
            need(bool(grads) and torch.stack([g.isfinite().all() for g in grads]).all().item(),
                 "missing or nonfinite gradient")
            self.gradient_tensors = len(grads)

        def observe_update(self, opt, args, kwargs):
            observed["optimizer_steps"] += 1
            step = observed["optimizer_steps"]
            receipt = {"step": step, "state_parameter_count": len(self.state)}
            if mode == "smoke":
                tensors = [p for p in self.state]
                tensors.extend(v for s in self.state.values() for v in s.values()
                               if torch.is_tensor(v) and v.is_cuda)
                need(bool(tensors) and torch.stack([v.isfinite().all() for v in tensors]).all().item(),
                     "nonfinite optimizer state or parameter")
                adam_steps = sorted({int(s["step"]) for s in self.state.values()})
                need(adam_steps == [step], f"unexpected AdamW state step: {adam_steps}")
                receipt.update(gradient_tensors=self.gradient_tensors, gradients_finite=True,
                               parameters_and_state_finite=True, adam_steps=adam_steps)
            append_json(arm_dir / "optimizer.jsonl", receipt)

    def observe_eval(model, tok, task, sets, step, *a, **kw):
        result = original_eval(model, tok, task, sets, step, *a, **kw)
        write_json(arm_dir / f"probe-step-{step}.json", kw["records"])
        return result

    grpo.load_model, grpo.ProblemSampler, torch.optim.AdamW = load, ObservedSampler, ObservedAdamW
    if mode == "smoke":
        grpo.greedy_eval = observe_eval
    try:
        summary = grpo.main(["--config", str(raw), "--device", "cuda"])
        torch.cuda.synchronize(0)
        need(observed == {"sampling_steps": steps, "optimizer_steps": steps}, f"missing steps: {observed}")
        need(len(models) == 2 and initial[0] == initial[1], "policy/reference initialization changed")
        policy_digest, reference_digest = map(parameter_digest, models)
        need(policy_digest != initial[0] and reference_digest == initial[1] and
             all(not p.requires_grad and p.grad is None for p in models[1].parameters()),
             "policy unchanged or reference updated")
        checkpoint = Path(summary["ckpt"])
        reloaded, tok = original_load(checkpoint, "cpu")
        reloaded_digest = parameter_digest(reloaded)
        need(reloaded_digest == policy_digest, "checkpoint did not reload the final policy")
        if mode == "smoke":
            task, _ = task_and_splits(cfg)
            rows = list(read_jsonl(Path(cfg["paths"]["data"]) / "eval/v1/probe.jsonl"))
            prompts = [task.format_prompt(task.from_dict(p)) for p in rows]
            views = {
                str(batch): grpo.generate_ids(models[0], tok, prompts, cfg["eval"]["max_new_tokens"],
                                             temperature=0.0, batch_size=batch)
                for batch in (1, 2)
            }
            need(views["1"] == views["2"], "tiny probe greedy outputs differ at eval batch sizes 1 and 2")
            write_json(arm_dir / "probe-batch-check.json", {"pids": [r["pid"] for r in rows], "tokens": views})
        write_json(arm_dir / "training.json", {
            "status": "passed", "mode": mode, "arm": arm, "base_sha256": file_id(BASE / "model.safetensors")["sha256"],
            "entry_point": f"{grpo.__file__}:main", "head": HEAD, **observed,
            "device": "cuda", "dtype": "fp32", "cuda_visible_devices": uuid,
            "initial_digest": initial[0], "final_policy_digest": policy_digest, "final_ref_digest": reference_digest,
            "reloaded_digest": reloaded_digest, "checkpoint": str(checkpoint),
            "checkpoint_weights": file_id(checkpoint / "model.safetensors"),
            "summary": str(run_dir / "summary.json"), "worker_seconds": time.monotonic() - started,
        })
    finally:
        grpo.load_model, grpo.ProblemSampler, torch.optim.AdamW = original_load, original_sampler, original_adamw
        grpo.greedy_eval = original_eval


if __name__ == "__main__":
    main()
