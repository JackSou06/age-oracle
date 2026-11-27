from dataclasses import replace
import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import numpy as np
from backend.core import ROOT, Policy, QuestionBank
from backend.simulation import make_cohort, play_cohort
from backend.optimizer import search



def paired_comparisons(runs, bootstrap_samples=10000, seed=1729):
    """Describe paired holdout differences; resample seeds, not independent users.

    Five default seeds are a small sample. These intervals are descriptive and do
    not establish a general BO advantage or replace larger independent studies.
    """
    rng = np.random.default_rng(seed)
    comparisons = []
    pairs = [("information_gain", "information_gain_map"),
             ("bo_optimized", "random_search_optimized"),
             ("bo_optimized", "grid_search_optimized"),
             ("bo_optimized", "information_gain")]
    for scenario in ("matched", "shifted"):
        for strategy_a, strategy_b in pairs:
            for metric in ("objective", "mae", "questions"):
                differences = []
                for run in runs:
                    rows = {t["strategy"]: t["metrics"] for t in run["tests"]
                            if t["scenario"] == scenario}
                    if strategy_a in rows and strategy_b in rows:
                        differences.append({"seed": run["seed"],
                                            "difference": rows[strategy_a][metric]-rows[strategy_b][metric]})
                if not differences:
                    continue
                values = np.array([d["difference"] for d in differences])
                interval = None
                if len(values) > 1:
                    boot = rng.choice(values, size=(bootstrap_samples, len(values)), replace=True).mean(axis=1)
                    interval = np.quantile(boot, [.025, .975]).tolist()
                comparisons.append({"scenario": scenario, "strategy_a": strategy_a,
                                    "strategy_b": strategy_b, "metric": metric,
                                    "mean_difference": float(values.mean()), "ci95": interval,
                                    "n_seeds": len(values), "seed_differences": differences})
    return comparisons


def main():
    p = argparse.ArgumentParser(description="Age Oracle: simulation-only policy benchmarks")
    p.add_argument("--budget", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    p.add_argument("--train-users", type=int, default=300)
    p.add_argument("--test-users", type=int, default=200)
    p.add_argument("--output", type=Path, default=ROOT/"results")
    args = p.parse_args()
    if args.budget < 6 or args.train_users < 1 or args.test_users < 1 or len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        p.error("Budget must be >=6; cohort sizes positive; seeds nonnegative and unique")
    args.output.mkdir(parents=True, exist_ok=True)
    bank = QuestionBank()
    runs, records = [], []
    for seed in args.seeds:
        train = make_cohort(bank, args.train_users, seed*100+1)
        searches = []
        for method in ("bo", "random", "grid"):
            print(f"seed={seed} search={method} budget={args.budget}", flush=True)
            result = search(bank, train, args.budget, seed, method)
            searches.append(result)
            (args.output/f"search_{seed}_{method}.json").write_text(json.dumps(result, indent=2))
        best = Policy(**searches[0]["best_policy"])
        policies = [("random", "random", Policy()), ("fixed", "fixed", Policy()),
                    ("information_gain", "ig", Policy()),
                    ("information_gain_map", "ig", replace(Policy(), estimator="map")),
                    ("bo_optimized", "adaptive", best),
                    ("random_search_optimized", "adaptive", Policy(**searches[1]["best_policy"])),
                    ("grid_search_optimized", "adaptive", Policy(**searches[2]["best_policy"])),
                    ("ig_same_stopping", "ig", best), ("random_same_stopping", "random", best)]
        tests = []
        for scenario, offset in (("matched", 2), ("shifted", 3)):
            cohort = make_cohort(bank, args.test_users, seed*100+offset, scenario)
            for name, selection, policy in policies:
                metrics, users = play_cohort(bank, policy, cohort, selection, seed)
                tests.append({"strategy": name, "scenario": scenario, "metrics": metrics,
                              "policy": policy.to_dict(), "selection": selection, "cohort_seed": cohort.seed})
                records.extend({"seed": seed, "scenario": scenario, "strategy": name, **u} for u in users)
        diagnostic, _ = play_cohort(bank, Policy(threshold=.95), train)
        runs.append({"seed": seed, "searches": searches, "tests": tests,
                     "diagnostic": {"threshold": .95, "confidence_met_rate": diagnostic["confidence_met_rate"]},
                     "cohort_seeds": {"search": seed*100+1, "matched": seed*100+2, "shifted": seed*100+3}})
    summary = []
    for scenario in ("matched", "shifted"):
        for strategy in [p[0] for p in policies]:
            rows = [t["metrics"] for r in runs for t in r["tests"]
                    if t["strategy"] == strategy and t["scenario"] == scenario]
            keys = [k for k in rows[0] if k != "reliability"]
            summary.append({"strategy": strategy, "scenario": scenario,
                            "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
                            "std": {k: float(np.std([r[k] for r in rows], ddof=1)) if len(rows)>1 else 0 for k in keys}})
    result = {"status": "complete", "simulation_only": True, "created_at": datetime.now(timezone.utc).isoformat(),
              "config": {"budget": args.budget, "seeds": args.seeds, "train_users": args.train_users,
                         "test_users": args.test_users, "lambda": .2, "max_questions": 40, "qualification_threshold": .95, "estimator": "median",
                         "question_count": len(bank.questions), "bank_version": bank.metadata["version"],
                         "bootstrap": {"samples": 10000, "seed": 1729, "unit": "paired seed",
                                       "interval": "95% percentile; descriptive with five seeds"}, "optimized_parameters": ["diversity", "cost"],
                         "bank_sha256": hashlib.sha256((ROOT/"data/questions.json").read_bytes()).hexdigest(),
                         "python": platform.python_version(), "packages": {p: version(p) for p in ("numpy", "botorch", "torch")}},
              "summary": summary, "runs": runs, "paired_comparisons": paired_comparisons(runs)}
    (args.output/"benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (args.output/"paired_comparisons.json").write_text(json.dumps(result["paired_comparisons"], indent=2))
    with (args.output/"users.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    # Select only among actually observed BO winners, using a separate validation cohort.
    # Final benchmark test cohorts do not determine the playable policy.
    validation = make_cohort(bank, args.train_users, 90001)
    candidates = []
    for run in runs:
        winner = next(s for s in run["searches"] if s["method"] == "bo")
        policy = Policy(**winner["best_policy"])
        metrics, _ = play_cohort(bank, policy, validation)
        candidates.append({"seed": run["seed"], "policy": policy.to_dict(), "validation_objective": metrics["objective"]})
    chosen = min(candidates, key=lambda c: c["validation_objective"])
    artifact = {"source": "observed_bo_winner_selected_on_independent_validation",
                "policy": chosen["policy"], "selected_bo_seed": chosen["seed"],
                "bank_sha256": result["config"]["bank_sha256"], "validation_seed": 90001,
                "validation_users": args.train_users, "validation_scenario": "matched", "candidates": candidates}
    (args.output/"deployed_policy.json").write_text(json.dumps(artifact, indent=2))
    print("Saved", args.output/"benchmark.json", flush=True)


if __name__ == "__main__":
    main()
