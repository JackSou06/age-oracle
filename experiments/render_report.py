"""Export benchmark tables and publication-friendly charts without rerunning BO."""
import argparse
import base64
import csv
import html
import json
import os
from pathlib import Path
import numpy as np
from backend.core import ROOT

# Keep Matplotlib's cache inside the checkout, not the user's home directory.
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"random": "Random questions", "fixed": "Fixed order", "information_gain": "Information gain",
          "information_gain_map": "Information gain / MAP",
          "random_search_optimized": "Random-search winner", "grid_search_optimized": "Grid-search winner",
          "bo_optimized": "BO policy", "ig_same_stopping": "IG / BO stopping", "random_same_stopping": "Random / BO stopping"}
COLORS = ["#297968", "#df8856", "#777cb0", "#9c7766", "#647a95", "#9b9b66"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"results/benchmark.json")
    args = parser.parse_args()
    output = args.input.parent
    data = json.loads(args.input.read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "figure.facecolor": "white"})
    def save(fig, name):
        fig.savefig(output/f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(output/f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for method, color, label in zip(("bo", "random", "grid"), COLORS, ("Bayesian optimization", "Random search", "Grid search")):
        y = np.array([[t["best_so_far"] for t in next(s for s in r["searches"] if s["method"] == method)["trace"]] for r in data["runs"]])
        x = np.arange(1, y.shape[1]+1)
        mean, std = y.mean(axis=0), y.std(axis=0, ddof=1) if len(y)>1 else np.zeros(y.shape[1])
        ax.plot(x, mean, label=label, color=color, linewidth=2)
        ax.fill_between(x, mean-std, mean+std, alpha=.12, color=color)
    ax.set(xlabel="Policy evaluations (including 5 shared initial points)", ylabel="Search-cohort best-so-far J (lower is better)", title="Policy search convergence · simulation only")
    ax.legend(frameon=False)
    save(fig, "convergence")

    primary = ("random", "fixed", "information_gain", "bo_optimized")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, scenario in zip(axes, ("matched", "shifted")):
        for strategy, color in zip(primary, (COLORS[1], COLORS[3], COLORS[2], COLORS[0])):
            row = next(r for r in data["summary"] if r["scenario"] == scenario and r["strategy"] == strategy)
            m, s = row["mean"], row["std"]
            ax.errorbar(m["questions"], m["mae"], xerr=s["questions"], yerr=s["mae"], fmt="o", capsize=3, color=color, label=LABELS[strategy])
        ax.set(xlabel="Average questions", ylabel="MAE (years)", title=scenario.capitalize()+" holdout cohort")
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Accuracy–effort tradeoff · error bars are across-seed standard deviations")
    save(fig, "tradeoff")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for ax, scenario in zip(axes, ("matched", "shifted")):
        ax.plot([0, 1], [0, 1], "--", color="#9aa49c", label="Ideal calibration")
        for strategy, color in (("information_gain", COLORS[2]), ("bo_optimized", COLORS[0])):
            bins = [b for r in data["runs"] for t in r["tests"] if t["scenario"] == scenario and t["strategy"] == strategy for b in t["metrics"]["reliability"]]
            pts = []
            for j in range(5):
                part = [b for b in bins if b.get("bin", min(4, int(b["confidence"]/.2))) == j]
                n = sum(b["count"] for b in part)
                if n:
                    pts.append((sum(b["confidence"]*b["count"] for b in part)/n,
                                sum(b["accuracy"]*b["count"] for b in part)/n))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=color, label=LABELS[strategy])
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted +/-2-year probability", ylabel="Empirical +/-2-year accuracy", title=scenario.capitalize()+" holdout cohort")
        ax.legend(frameon=False, fontsize=9)
    save(fig, "calibration")

    paired = [r for r in data.get("paired_comparisons", []) if r["metric"] == "objective"]
    if paired:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
        for ax, scenario in zip(axes, ("matched", "shifted")):
            rows = [r for r in paired if r["scenario"] == scenario]
            for i, row in enumerate(rows):
                mean, ci = row["mean_difference"], row["ci95"]
                ax.plot(mean, i, "o", color=COLORS[0])
                if ci is not None:
                    ax.plot(ci, [i, i], color=COLORS[0], linewidth=2)
                    ax.plot(ci, [i, i], "|", color=COLORS[0], markersize=8)
            ax.axvline(0, color="#8f9c91", linestyle="--")
            ax.set_yticks(range(len(rows)), [LABELS.get(r["strategy_a"], r["strategy_a"])+" minus\n"+LABELS.get(r["strategy_b"], r["strategy_b"]) for r in rows], fontsize=9)
            ax.invert_yaxis()
            ax.set(xlabel="Paired holdout J difference (A - B)", title=scenario.capitalize()+" holdout")
        fig.suptitle("Seed-level paired differences · negative values favor the first strategy")
        save(fig, "paired_differences")

    fields = ["strategy", "scenario"] + [f"{k}_{s}" for k in data["summary"][0]["mean"] for s in ("mean", "std")]
    with (output/"summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"strategy": r["strategy"], "scenario": r["scenario"], **{f"{k}_{s}": r[s][k] for k in r["mean"] for s in ("mean", "std")}} for r in data["summary"])
    tables = []
    for scenario in ("matched", "shifted"):
        rows = []
        for r in data["summary"]:
            if r["scenario"] != scenario:
                continue
            m, s = r["mean"], r["std"]
            rows.append(f'<tr><td>{html.escape(LABELS.get(r["strategy"], r["strategy"]))}</td><td>{m["mae"]:.2f} ± {s["mae"]:.2f}</td><td>{m["questions"]:.2f} ± {s["questions"]:.2f}</td><td>{m["within2_accuracy"]:.1%}</td><td>{m["objective"]:.2f} ± {s["objective"]:.2f}</td></tr>')
        tables.append(f'<h2>{scenario.capitalize()} holdout</h2><div class="scroll"><table><thead><tr><th>Strategy</th><th>MAE, years</th><th>Questions</th><th>±2 accuracy</th><th>J</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    paired_rows = []
    for row in paired:
        ci = row["ci95"]
        interval = "not available (one seed)" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        pair_label = html.escape(LABELS.get(row["strategy_a"], row["strategy_a"]))+" − "+html.escape(LABELS.get(row["strategy_b"], row["strategy_b"]))
        paired_rows.append(f'<tr><td>{row["scenario"]}</td><td>{pair_label}</td><td>{row["mean_difference"]:+.3f}</td><td>{interval}</td><td>{row["n_seeds"]}</td></tr>')
    paired_section = (('<h2>Paired holdout comparisons</h2><p>Differences are A − B, so negative J favors A. Intervals are 95% percentile bootstrap intervals over paired seed-level differences, not independently resampled users. The default five seeds are a small sample; these intervals are descriptive and do not establish a general advantage.</p><div class="scroll"><table><tr><th>Scenario</th><th>A − B</th><th>Mean ΔJ</th><th>Bootstrap interval</th><th>Seeds</th></tr>'+''.join(paired_rows)+'</table></div>') if paired_rows else '')
    images = []
    for name, caption in (("convergence", "Shading shows across-seed standard deviation, not a confidence interval."), ("tradeoff", "Independent holdout results. Lower and further left is better; neither metric alone describes the tradeoff."), ("calibration", "Five fixed-width confidence bins, pooled across seeds. Empty bins omitted. Model mismatch exposes overconfidence."), ("paired_differences", "Intervals resample paired seed-level differences. Small seed counts provide descriptive uncertainty, not proof of superiority.")):
        if not (output/f"{name}.png").exists():
            continue
        encoded = base64.b64encode((output/f"{name}.png").read_bytes()).decode()
        images.append(f'<figure><img alt="{name}" src="data:image/png;base64,{encoded}"><figcaption>{caption}</figcaption></figure>')
    best_rows = []
    for run in data["runs"]:
        search = next(s for s in run["searches"] if s["method"] == "bo")
        p = search["best_policy"]
        best_rows.append(f'<tr><td>{run["seed"]}</td><td>{p["threshold"]:.4f}</td><td>{p["diversity"]:.4f}</td><td>{p["cost"]:.4f}</td><td>{search["best_objective"]:.3f}</td><td>{run["diagnostic"]["confidence_met_rate"]:.1%}</td></tr>')
    warnings = [(r["seed"], s["method"], t["iteration"], message) for r in data["runs"] for s in r["searches"] for t in s["trace"] for message in t["warnings"]]
    warning_text = f'{len(warnings)} acquisition/fit warning(s) were retained in the raw trace; an internal acquisition retry is not an extra policy evaluation.'
    for seed, method, iteration, message in warnings:
        warning_text += f'<p>Seed {seed}, {method}, iteration {iteration}: {html.escape(message)}</p>'
    config = data["config"]
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Age Oracle simulation results</title><style>body{{font:16px/1.75 system-ui,sans-serif;color:#263d32;background:#f4f7f3;margin:0}}main{{max-width:1100px;margin:40px auto;padding:32px;background:white;border:1px solid #dbe4da;border-radius:15px}}h1{{font:44px Georgia,serif;margin:0}}h2{{font-size:23px;margin-top:35px}}.tag{{color:#a46a39;font-weight:600}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}}td,th{{padding:11px 13px;border-bottom:1px solid #dce6db;text-align:left}}th{{background:#eff5ec}}img{{width:100%;height:auto}}figure{{margin:40px 0}}figcaption{{font-size:14px;color:#637661}}code{{overflow-wrap:anywhere}}@media(max-width:700px){{main{{margin:0;padding:22px;border:0}}h1{{font-size:34px}}}}</style><main><p class="tag">SIMULATION ONLY · UNCALIBRATED QUESTION MODEL</p><h1>Age Oracle experiment results</h1><p>Question bank {html.escape(str(config.get('bank_version', 'unknown')))}: {config.get('question_count', 'unknown')} questions. The game uses an observed BO strategy selected on an independent validation cohort; all games use adaptive selection with a 40-question cap. The fixed-order baseline interleaves categories.</p><p>{len(config['seeds'])} independent seeds; {config['budget']} evaluations per search method, including 5 shared initial policies; {config['train_users']} search respondents and {config['test_users']} independent test respondents per scenario per seed.</p><p>Minimize J = MAE + 0.2 × average questions. Qualification requires at least 95% model probability within +/-2 years. BO optimizes diversity and answer-cost weights; the stopping threshold is fixed at 0.95 and the question limit is 40. Default age estimation uses the posterior median, with an equal-setup MAP ablation. Winners from BO, random search, and grid search are all evaluated on the same holdout cohorts. Results show a tradeoff, not a claim that BO improves every metric. Simulated results do not establish performance with real people.</p>{''.join(tables)}{paired_section}{''.join(images)}<h2>Observed best BO policies</h2><div class="scroll"><table><tr><th>Seed</th><th>Threshold</th><th>Diversity</th><th>Cost weight</th><th>Search J</th><th>95% diagnostic stop rate</th></tr>{''.join(best_rows)}</table></div><h2>Reproducibility</h2><p>Question-bank SHA256: <code>{config['bank_sha256']}</code></p><p>Python {config['python']}; {html.escape(str(config['packages']))}. Search/test seeds are seed×100+1/2/3. Every person’s answer to every question is sampled before policy evaluation and reused across strategies.</p><p>Matched: likelihood-based answers and 8% skips. Shifted: person-level age offsets, correlated category preferences, response noise, and 15% skips. Values are means ± sample standard deviations across seeds.</p><h2>Optimizer diagnostics</h2><p>{warning_text}</p><p>Regenerate with <code>python -m experiments.run_benchmark</code> followed by <code>python -m experiments.render_report</code>.</p></main></html>'''
    (output/"report.html").write_text(document)
    print("Saved report.html, summary.csv, and PNG/SVG charts")


if __name__ == "__main__":
    main()
