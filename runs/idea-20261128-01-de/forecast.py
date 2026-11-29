"""Estimate using the real two-step timings and the earlier full greedy evaluation."""
import argparse
import math
from pathlib import Path
from statistics import fmean

from common import ARMS, CAP, FORMAL_STEPS, REFERENCE_SUMMARY, RUN, SHUTDOWN, need, read_json, read_jsonl, write_json
from control import total_charged


def estimate(ledger):
    smoke = ledger["attempts"]["smoke"]
    need(smoke["state"] == "passed", "forecast requires two successful real CUDA smokes")
    reference = read_json(REFERENCE_SUMMARY)
    reference_metrics = list(read_jsonl(REFERENCE_SUMMARY.with_name("metrics.jsonl")))
    need(reference["steps"] == len(reference_metrics) == FORMAL_STEPS, "prior full timing shape")
    eval_seconds = reference["eval_minutes"] * 60
    reference_training = sum(r["sec_rollout"] + r["sec_update"] for r in reference_metrics)
    # The trainer's overall time includes its eval and per-step timing, plus
    # checkpoint saves and logging. The supervisor observes setup and cleanup.
    formal_overhead = max(0.0, reference["minutes"] * 60 - eval_seconds - reference_training)
    arms = {}
    for arm in ARMS:
        a = smoke["arms"][arm]
        evidence = a["training"]
        train_per_step = [r + u for r, u in zip(evidence["rollout_seconds_by_step"], evidence["update_seconds_by_step"])]
        need(len(train_per_step) == 2, f"missing smoke timing: {arm}")
        smoke_overhead = max(0, a["elapsed_seconds"] - sum(train_per_step) - evidence["eval_seconds"])
        extras = formal_overhead + smoke_overhead + SHUTDOWN
        arms[arm] = {
            "rollout_seconds_by_step": evidence["rollout_seconds_by_step"],
            "update_seconds_by_step": evidence["update_seconds_by_step"],
            "smoke_probe_seconds": evidence["eval_seconds"],
            "mean_train_seconds_per_step": fmean(train_per_step),
            "projected_training_seconds": fmean(train_per_step) * FORMAL_STEPS,
            "projected_formal_eval_seconds": eval_seconds,
            "prior_trainer_residual_seconds": formal_overhead,
            "observed_smoke_residual_seconds": smoke_overhead,
            "shutdown_seconds": SHUTDOWN,
            "projected_seconds": fmean(train_per_step) * FORMAL_STEPS + eval_seconds + extras,
            "two_step_fast_slow_sensitivity_seconds": [
                min(train_per_step) * FORMAL_STEPS + eval_seconds + extras,
                max(train_per_step) * FORMAL_STEPS + eval_seconds + extras,
            ],
        }
    used = sum(smoke["charged_seconds"].values())
    available = CAP - used
    rounded_required = sum(math.ceil(a["projected_seconds"]) for a in arms.values())
    return {"reference_summary": str(REFERENCE_SUMMARY), "reference_metrics": str(REFERENCE_SUMMARY.with_name("metrics.jsonl")),
            "arms": arms, "smoke_charged_seconds": used, "prior_formal_eval_seconds_per_arm": eval_seconds,
            "required_formal_gpu_seconds": rounded_required, "required_with_smokes": rounded_required + used,
            "remaining_after_smokes_seconds": available, "gap_to_cap_seconds": max(0, rounded_required - available),
            "fits_cap": rounded_required <= available, "cap_seconds": ledger["cap_seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    ledger = read_json(RUN / "accounting.json")
    total_charged(ledger)
    forecast = estimate(ledger)
    if args.write:
        write_json(RUN / "forecast.json", forecast)
    print(forecast)


if __name__ == "__main__":
    main()
