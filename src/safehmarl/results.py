"""Compute inspection statistics from archived missions or a new evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from safehmarl.paths import resource_root

LABELS = {"execution_aware": "GNN", "vrp": "VRP", "haal": "HAAL", "reda": "REDA"}
POLICIES = {"qppo": "SE(3)-QPPO", "mappo": "MAPPO", "ippo": "IPPO"}
METRICS = (
    "safe_success",
    "restricted_duration_s",
    "path_m",
    "nominal_effort",
    "unfinished_switches",
)
CONTROLLER_METRICS = (
    "safe_success",
    "restricted_duration_s",
    "coverage",
    "applied_delta_v_m_s",
    "translation_correction_rms_m_s2",
    "near_field_s",
    "near_field_samples",
)


def _write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read(data, name):
    return np.genfromtxt(
        data / "components" / name, names=True, delimiter=",", dtype=None, encoding="utf-8"
    )


def _groups(rows, column, names):
    return {name: rows[rows[column] == name] for name in names}


def _allocation_table(methods):
    table = []
    for name, metrics in methods.items():
        table.append(
            {
                "method": LABELS.get(name, name),
                "safe_success_pct": 100 * float(metrics["safe_success"].mean()),
                "restricted_time_s": float(metrics["restricted_duration_s"].mean()),
                "total_path_m": float(metrics["path_m"].mean()),
                "nominal_effort": float(metrics["nominal_effort"].mean()),
                "unfinished_switches": float(metrics["unfinished_switches"].mean()),
            }
        )
    return table


def _visit_intervals(gaps, count, seed):
    """Resample fits and missions independently, keeping each baseline paired with GNN."""
    rng = np.random.default_rng(seed)
    n_fits, n_missions = gaps.shape[:2]
    samples = np.empty((count, *gaps.shape[2:]))
    for draw in range(count):
        fits = rng.integers(n_fits, size=n_fits)
        missions = rng.integers(n_missions, size=n_missions)
        samples[draw] = gaps[fits[:, None], missions].mean(axis=(0, 1))
    return np.quantile(samples, [0.025, 0.975], axis=0)


def allocation(data):
    """Table 2 and time saved at each successive observation in Fig. 5."""
    config = json.loads((resource_root() / "configs/evaluation.json").read_text())
    with np.load(data / "allocation/evaluation.npz") as archive:
        methods = {name: {key: archive[f"{name}__{key}"] for key in METRICS} for name in LABELS}
        visits = {
            label: np.sort(archive[f"{name}__first_visit_step"], axis=-1)[..., :8] * config["dt_s"]
            for name, label in LABELS.items()
        }
    baselines = ("VRP", "HAAL", "REDA")
    gaps = np.stack([visits[name] - visits["GNN"] for name in baselines], axis=-1)
    intervals = _visit_intervals(gaps, config["bootstrap_replicates"], config["bootstrap_seed"])
    return _allocation_table(methods), {
        "acceptance_s": {k: v.mean(axis=(0, 1)).tolist() for k, v in visits.items()},
        "gnn_savings_s": {
            name: {
                "mean": gaps[..., i].mean(axis=(0, 1)).tolist(),
                "ci95": intervals[..., i].tolist(),
            }
            for i, name in enumerate(baselines)
        },
    }


def evaluation(path):
    """Read completed batches from the evaluate command, in mission order."""
    path = Path(path)
    if path.is_dir():
        path = path / "evaluation.json"
    run = json.loads(path.read_text())
    by_controller = run.get("study") == "controller"
    metrics = CONTROLLER_METRICS if by_controller else METRICS
    methods = {}
    for profile in run["profiles"].values():
        if by_controller:
            method = POLICIES.get(profile["controller"], profile["controller"])
        else:
            method = profile["method"].replace("-", "_")
        batches = profile["batches"]
        if [b["seed"] for b in batches] != run["mission_seeds"]:
            raise ValueError("Profiles must share the same ordered mission seeds")
        parts = [json.loads((path.parent / b["metrics"]).read_text()) for b in batches]
        group = methods.setdefault(method, {key: [] for key in metrics})
        for key in metrics:
            values = np.asarray([part.get("metrics", part)[key] for part in parts])
            if values.shape != (len(batches), run["missions_per_seed"]):
                raise ValueError(f"Unexpected batch shape for {method}: {key}")
            group[key].append(values.ravel())
    if not methods:
        raise ValueError("No evaluation profiles")
    arrays = {
        name: {key: np.stack(rows) for key, rows in group.items()}
        for name, group in methods.items()
    }
    if by_controller:
        for group in arrays.values():
            group["total_delta_v_m_s"] = group.pop("applied_delta_v_m_s")
            group["correction_rms_m_s2"] = group.pop("translation_correction_rms_m_s2")
            valid = group["near_field_samples"] > 0
            group["near_field_s"] = group["near_field_s"][valid]
        table = _controller_table(arrays)
        for row in table:
            row["correction_rms_m_s2"] = float(arrays[row["policy"]]["correction_rms_m_s2"].mean())
        return table
    return _allocation_table(arrays)


def _controller_table(groups):
    return [
        {
            "policy": policy,
            "restricted_time_s": float(r["restricted_duration_s"].mean()),
            "total_delta_v_m_s": float(r["total_delta_v_m_s"].mean()),
            "near_field_s": float(r["near_field_s"].mean()) if r["near_field_s"].size else None,
            "safe_completion_pct": 100 * float(r["safe_success"].mean()),
            "coverage_pct": 100 * float(r["coverage"].mean()),
        }
        for policy, r in groups.items()
    ]


def controllers(data):
    """Table 3. Each mission contributes one near-field mean."""
    groups = _groups(_read(data, "controller.csv"), "policy", POLICIES.values())
    return _controller_table(groups)


def _across_fits(groups, metrics):
    result = {}
    for name, rows in groups.items():
        n = int(rows["missions"].sum())
        safe = int(rows["safe_completions"].sum())
        result[name] = {
            "runs": n,
            "safe_completions": safe,
            "safe_success_pct": 100 * safe / n,
            **{key: float(np.average(rows[key], weights=rows["missions"])) for key in metrics},
        }
    return result


def persistence(data):
    groups = _groups(_read(data, "persistence.csv"), "rule", ("time", "completion", "progress"))
    return _across_fits(groups, ("restricted_duration_s", "path_m", "nominal_effort"))


def controller_seeds(data):
    groups = _groups(_read(data, "controller_seeds.csv"), "policy", POLICIES.values())
    return _across_fits(
        groups, ("restricted_duration_s", "total_delta_v_m_s", "correction_rms_m_s2")
    )


def safety(data):
    groups = _groups(_read(data, "safety.csv"), "filter", ("clipping", "cbf"))
    return {
        name: {
            "missions": len(r),
            "safe_completions": int(r["safe_success"].sum()),
            "mean_duration_s": float(r["duration_s"].mean()),
            "mean_applied_effort": float(r["applied_effort"].mean()),
            "pair_violations": int((r["pair_margin_m"] < 0).sum()),
            "gateway_violations": int((r["gateway_clearance_m"] < 0).sum()),
            "mesh_contact_missions": int((r["mesh_contact_substeps"] > 0).sum()),
        }
        for name, r in groups.items()
    }


def substeps(data):
    rows = _read(data, "substeps.csv")
    return {
        "missions": int(rows["missions"].sum()),
        "min_pair_margin_m": float(rows["min_pair_margin_m"].min()),
        "min_gateway_clearance_m": float(rows["min_gateway_clearance_m"].min()),
        "mesh_contacts": int(rows["mesh_contacts"].sum()),
    }


def learning_curves(data):
    groups = _groups(_read(data, "training.csv"), "policy", POLICIES.values())
    curves = {}
    for name, rows in groups.items():
        rounds = [rows[rows["round"] == i] for i in np.unique(rows["round"])]
        curves[name] = {
            key: np.array([r[key] for r in rounds])
            for key in ("joint_steps", "mission_return", "coverage", "safe_completion")
        }
    return curves


def figures(data, out, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "legend.frameon": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": "#DCE4EA",
            "grid.linewidth": 0.6,
        }
    )
    colors = ("#2878B5", "#E09F3E", "#337F73", "#8355A3")
    allocation_colors = (colors[0], "#CB7421", "#328568", colors[3])
    markers = ("o", "s", "^", "D")

    def save(fig, name):
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)

    fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.2))
    x = np.arange(1, 9)
    for i, (name, times) in enumerate(report["allocation"]["acceptance_s"].items()):
        style = {"color": allocation_colors[i], "marker": markers[i], "mfc": "white", "ms": 4}
        left.plot(x, times, label=name, **style)
        if name != "GNN":
            savings = report["allocation"]["gnn_savings_s"][name]
            right.plot(x, savings["mean"], **style)
            right.fill_between(x, *savings["ci95"], color=allocation_colors[i], alpha=0.14)
    for axis, ylabel in zip(
        (left, right), ("Mean time to acceptance (s)", "Time saved by GNN (s)")
    ):
        axis.set(xticks=x, xlabel="Number of accepted viewpoints", ylabel=ylabel)
    right.axhline(0, color="black", linestyle="--", linewidth=0.7)
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=4)
    save(fig, "allocation")

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
    intervals = json.loads((data / "components/persistence_ci.json").read_text())
    retention = report["persistence"]
    labels = {
        "safe_success_pct": "Safe completion (%)",
        "restricted_duration_s": "Restricted time (s)",
        "path_m": "Total path length (m)",
        "nominal_effort": "Nominal effort",
    }
    fits = _groups(_read(data, "persistence.csv"), "rule", retention)
    rule_colors = (*allocation_colors[1:3], allocation_colors[0])
    x = np.arange(len(retention))
    for ax, (key, label) in zip(axes.flat, labels.items()):
        means = np.array([r[key] for r in retention.values()])
        lo, hi = np.array([intervals[k][key] for k in retention]).T
        ax.errorbar(x, means, yerr=[means - lo, hi - means], fmt="none", ecolor="black", capsize=3)
        if key == "safe_success_pct":
            by_fit = np.array([100 * r["safe_completions"] / r["missions"] for r in fits.values()])
            ax.plot(x, by_fit, color="#788797", lw=1)
            for j, color in enumerate(rule_colors):
                ax.scatter(
                    np.full(by_fit.shape[1], j), by_fit[j], s=25, color=color, ec="white", zorder=3
                )
            ax.plot(x, means, "D", ms=5, mfc="white", mec="black", zorder=4)
            ax.set_ylim(50, 103)
        else:
            ax.bar(x, means, color=rule_colors, width=0.48)
            for j, rows in enumerate(fits.values()):
                ax.plot(
                    j + np.linspace(-0.09, 0.09, len(rows)),
                    rows[key],
                    "o",
                    ms=4,
                    mfc="white",
                    mec="black",
                    zorder=3,
                )
        ax.set_xticks(x, ["Time-\nbased", "Completion-\nbased", "Progress-\nbased"])
        ax.set(xlim=(-0.45, 2.45), ylabel=label)
    save(fig, "coordination")

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
    panels = (
        ("mission_return", "Mission return"),
        ("mission_return", "Mission return"),
        ("coverage", "Coverage (%)"),
        ("safe_completion", "Safe completion (%)"),
    )
    for i, (name, curve) in enumerate(learning_curves(data).items()):
        for j, (ax, (key, label)) in enumerate(zip(axes.flat, panels)):
            scale, unit = (1e3, "thousands") if j == 1 else (1e6, "millions")
            x = curve["joint_steps"].mean(axis=1) / scale
            y = curve[key] * (1 if key == "mission_return" else 100)
            ax.plot(
                x, y.mean(axis=1), color=colors[i], marker=markers[i], ms=4, mfc="white", label=name
            )
            ax.fill_between(x, y.min(axis=1), y.max(axis=1), color=colors[i], alpha=0.14)
            ax.set(xlabel=f"Joint steps ({unit})", ylabel=label)
    axes[0, 1].set_xlim(0, 120)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    save(fig, "training")

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))
    history = _read(data, "safety_history.csv")
    labels = {
        "pair_margin_m": "Pairwise clearance (m)",
        "gateway_clearance_m": "Gateway clearance (m)",
        "coverage": "Coverage (%)",
        "applied_effort": "Cumulative applied effort",
    }
    for ax, (key, label) in zip(axes.flat, labels.items()):
        for variant, text, color in (
            ("clipping", "Without CBF Filter", "#BF453B"),
            ("cbf", "With CBF Filter", colors[0]),
        ):
            rows = history[history["filter"] == variant]
            if key == "coverage":
                ax.step(rows["time_s"], 100 * rows[key], where="post", label=text, color=color)
            else:
                ax.plot(rows["time_s"], rows[key], label=text, color=color)
        ax.set(xlabel="Time (s)", ylabel=label)
        if key.endswith("_m"):
            ax.axhline(0, color="black", ls="--", lw=0.7)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2)
    save(fig, "safety")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=resource_root() / "data")
    parser.add_argument("--output", type=Path, default=Path("outputs/paper"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluation", type=Path, help="Evaluation directory or evaluation.json")
    mode.add_argument("--figures", action="store_true", help="Plot archived comparisons")
    args = parser.parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if args.evaluation:
        table = evaluation(args.evaluation)
        _write_csv(out / "evaluation.csv", table)
    else:
        table, allocation_report = allocation(args.data)
        table3 = controllers(args.data)
        _write_csv(out / "table2.csv", table)
        _write_csv(out / "table3.csv", table3)
        report = {
            "allocation": allocation_report,
            "persistence": persistence(args.data),
            "controller_seeds": controller_seeds(args.data),
            "safety": safety(args.data),
            "substeps": substeps(args.data),
        }
        (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        if args.figures:
            figures(args.data, out / "figures", report)
    print(f"Results saved to {out}")


if __name__ == "__main__":
    main()
