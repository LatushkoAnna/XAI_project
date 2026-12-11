import itertools
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {"A": "pooled", "B": "nodes"}


def load_config(config):
    folder = ROOT / "experiments" / CONFIGS[config] / "results"
    policies = []
    for model, prefix in (("GPT-6.2", "chatgpt_6_2"), ("Qwen", "qwen")):
        for attempt in range(1, 6):
            result = json.loads((folder / f"{prefix}_{attempt:02}.json").read_text())
            policies.append((f"{model} {attempt:02}", result))
    baselines = [(name, json.loads((folder / f"baselines/{file}.json").read_text()))
                 for name, file in (("FCFS", "fcfs"), ("Backfill", "backfill"))]
    return policies, baselines


def rank_comparison(x, y):
    # Lower waiting times win; ties count as half a win.
    def wins(a, b):
        return sum(1 if p < q else 0.5 if p == q else 0 for p in a for q in b)

    n, m = len(x), len(y)
    observed = wins(x, y)
    center = n * m / 2
    combined = x + y
    extreme = total = 0
    for indices in itertools.combinations(range(n + m), n):
        chosen = set(indices)
        a = [combined[i] for i in indices]
        b = [combined[i] for i in range(n + m) if i not in chosen]
        extreme += abs(wins(a, b) - center) >= abs(observed - center)
        total += 1
    probability = observed / (n * m)
    return {"gpt_n": n, "qwen_n": m, "pairwise_gpt_win_fraction": probability,
            "cliffs_delta_favoring_gpt": 2 * probability - 1,
            "two_sided_permutation_p": extreme / total, "label_allocations": total}


def binomial_interval(k, n):
    # Two-sided 95% Clopper-Pearson interval, by binomial-tail inversion.
    def tail(p, first, last):
        return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j)
                   for j in range(first, last + 1))

    def boundary(test):
        left, right = 0.0, 1.0
        for _ in range(70):
            middle = (left + right) / 2
            if test(middle):
                right = middle
            else:
                left = middle
        return (left + right) / 2

    lower = boundary(lambda p: tail(p, k, n) >= 0.025) if k else 0.0
    upper = boundary(lambda p: tail(p, 0, k) <= 0.025) if k < n else 1.0
    return [lower, upper]


def pareto_front(policies, second_metric):
    valid = [(label, r) for label, r in policies if r["status"] == "VALID"]
    groups = {}
    for label, r in valid:
        point = (r["mean_wait_seconds"], r[second_metric])
        dominated = any(other["mean_wait_seconds"] <= point[0]
                        and other[second_metric] <= point[1]
                        and (other["mean_wait_seconds"] < point[0] or other[second_metric] < point[1])
                        for _, other in valid)
        if not dominated:
            groups.setdefault(point, []).append(label)
    return [{"mean_wait_seconds": point[0], second_metric: point[1], "policies": labels}
            for point, labels in sorted(groups.items())]


def calculate():
    output = {}
    for config in CONFIGS:
        policies, baselines = load_config(config)
        backfill = dict(baselines)["Backfill"]
        models = {model: [r for label, r in policies if label.startswith(model)]
                  for model in ("GPT-6.2", "Qwen")}
        valid = {model: [r for r in results if r["status"] == "VALID"]
                 for model, results in models.items()}
        averages, rates = {}, {}
        for model, results in models.items():
            averages[model] = {"valid_policies": len(valid[model])}
            for metric in ("mean_wait_seconds", "p95_wait_seconds"):
                values = [r[metric] for r in valid[model]]
                average = statistics.mean(values)
                averages[model][metric] = {
                    "median": statistics.median(values), "average": average,
                    "baseline": backfill[metric],
                    "average_change_pct": 100 * (average / backfill[metric] - 1),
                }
            useful = sum(r["mean_wait_seconds"] < backfill["mean_wait_seconds"]
                         and r["p95_wait_seconds"] < backfill["p95_wait_seconds"]
                         for r in valid[model])
            rates[model] = {
                "valid": {"successes": len(valid[model]), "attempts": len(results),
                          "ci95": binomial_interval(len(valid[model]), len(results))},
                "valid_and_better_mean_and_p95": {
                    "successes": useful, "attempts": len(results),
                    "ci95": binomial_interval(useful, len(results))},
            }
        comparison = rank_comparison([r["mean_wait_seconds"] for r in valid["GPT-6.2"]],
                                     [r["mean_wait_seconds"] for r in valid["Qwen"]])
        output[config] = {
            "averages": averages, "mean_wait_comparison_valid_only": comparison,
            "generation_success_intervals": rates,
            "pareto": {metric: pareto_front(policies + baselines, metric)
                       for metric in ("p95_wait_seconds", "p99_wait_seconds")},
        }

    # Holm correction for the two primary mean-wait model comparisons.
    ordered = sorted(output, key=lambda config: output[config]["mean_wait_comparison_valid_only"]["two_sided_permutation_p"])
    previous = 0.0
    for rank, config in enumerate(ordered):
        comparison = output[config]["mean_wait_comparison_valid_only"]
        adjusted = max(previous, min(1.0, (len(ordered) - rank) * comparison["two_sided_permutation_p"]))
        comparison["holm_p_two_mean_comparisons"] = adjusted
        previous = adjusted
    return output


def plot_node_frontiers():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    policies, baselines = load_config("B")
    valid = [(label, r) for label, r in policies + baselines
             if r["status"] == "VALID" and label != "FCFS"]
    colors = {"GPT-6.2": "#117D86", "Qwen": "#B57532", "Backfill": "#64748B"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), layout="constrained")
    offsets = [
        {"GPT-6.2 01": (3.80, 15.45), "GPT-6.2 02": (2.49, 12.45),
         "GPT-6.2 03": (3.43, 13.15), "GPT-6.2 04": (2.23, 8.00),
         "GPT-6.2 05": (2.98, 11.02), "Qwen 01": (4.30, 17.65),
         "Qwen 03": (4.15, 13.72), "Backfill": (4.54, 15.40)},
        {"GPT-6.2 01": (3.78, 78.9), "GPT-6.2 02": (2.80, 44.7),
         "GPT-6.2 03": (3.72, 63.0), "GPT-6.2 04": (2.05, 44.7),
         "GPT-6.2 05": (2.99, 52.3), "Qwen 01": (4.40, 29.5),
         "Qwen 03": (3.89, 29.5), "Backfill": (4.62, 41.5)},
    ]
    for panel, (ax, metric, title) in enumerate(zip(axes,
            ("p95_wait_seconds", "p99_wait_seconds"), ("Mean and P95", "Mean and P99"))):
        frontier = pareto_front(policies + baselines, metric)
        for label, r in valid:
            if label == "Qwen 05":
                continue
            group = "GPT-6.2" if label.startswith("GPT-6.2") else "Qwen" if label.startswith("Qwen") else "Backfill"
            x, y = r["mean_wait_seconds"] / 3600, r[metric] / 3600
            marker = "s" if group == "Backfill" else "o"
            ax.scatter(x, y, s=55, c=colors[group], marker=marker, zorder=3)
            short = label.replace("GPT-6.2 ", "G").replace("Qwen ", "Q")
            if label == "Qwen 01":
                short = "Q01 / Q05"
            ax.annotate(short, (x, y), xytext=offsets[panel][label], fontsize=10,
                        arrowprops={"arrowstyle": "-", "color": colors[group], "lw": 0.7},
                        color=colors[group], zorder=4)
        for point in frontier:
            ax.scatter(point["mean_wait_seconds"] / 3600, point[metric] / 3600,
                       s=190, facecolors="none", edgecolors="#152A43", linewidths=1.5, zorder=2)
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
        ax.set_xlabel("Mean waiting time (hours)", fontsize=11)
        ax.set_ylabel(("P95" if panel == 0 else "P99") + " waiting time (hours)", fontsize=11)
        ax.set_xlim(1.9, 5.17)
        ax.set_ylim((7.2, 18.5) if panel == 0 else (27, 84))
        ax.grid(color="#E2E8F0", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], marker="s" if model == "Backfill" else "o",
                      color=color, linestyle="none", label=model)
               for model, color in colors.items()]
    handles.append(Line2D([], [], marker="o", color="#152A43", markerfacecolor="none",
                          markersize=11, linestyle="none", label="Nondominated"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    folder = ROOT / "report/figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "node_pareto.png", dpi=200)
    fig.savefig(folder / "node_pareto.svg")
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2))
    plot_node_frontiers()
