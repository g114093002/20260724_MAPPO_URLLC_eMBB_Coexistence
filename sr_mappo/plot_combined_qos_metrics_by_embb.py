from __future__ import annotations

import argparse
import ast
import csv
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _pretty_policy_label(label: str) -> str:
    raw = str(label).strip()
    lowered = raw.lower()
    explicit = {
        "greedy": "Greedy",
        "pure_puncturing": "Pure Puncturing",
        "pure_superposition": "Pure Superposition",
        "random_scheduler": "Random Scheduler",
        "mappo": "MAPPO",
        "mappo (v17zza)": "MAPPO",
    }
    if lowered in explicit:
        return explicit[lowered]
    return raw.replace("_", " ").title()


def _read_rows(path: Path) -> List[Dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: List[Dict[str, object]] = []
        for row in reader:
            parsed: Dict[str, object] = {
                str(key).strip().lstrip("\ufeff"): value
                for key, value in dict(row).items()
            }
            for key in ("embb_users", "urllc_users", "packet_bits", "seed", "episode_index"):
                if key in parsed and parsed[key] not in (None, "", "None"):
                    parsed[key] = int(round(float(str(parsed[key]))))
            for key, value in list(parsed.items()):
                if key in {"policy", "policy_label", "embb_user_rates_after", "embb_user_powers_after", "method", "scenario_label", "mother_topology_id"}:
                    continue
                if isinstance(value, str) and value not in ("", "None"):
                    try:
                        parsed[key] = float(value)
                    except Exception:
                        pass
            policy_label = str(parsed.get("policy_label", parsed.get("policy", "")) or "")
            parsed["policy_label"] = _pretty_policy_label(policy_label)
            rows.append(parsed)
        return rows


def _parse_rate_list(value: object) -> List[float]:
    if isinstance(value, list):
        return [float(v) for v in value]
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return []
    if not isinstance(parsed, (list, tuple)):
        return []
    return [float(v) for v in parsed]


def _policy_order(rows: List[Dict[str, object]]) -> List[str]:
    ordered: "OrderedDict[str, None]" = OrderedDict()
    preferred = ["Greedy", "MAPPO", "Pure Puncturing", "Pure Superposition", "Random Scheduler"]
    existing = {str(row["policy_label"]) for row in rows}
    for label in preferred:
        if label in existing:
            ordered[label] = None
    for row in rows:
        ordered[str(row["policy_label"])] = None
    return list(ordered.keys())


def _legend_style_map(policy_labels: List[str]) -> Dict[str, str]:
    palette = {
        "Greedy": "#4C78A8",
        "Pure Puncturing": "#F58518",
        "Pure Superposition": "#54A24B",
        "Random Scheduler": "#B279A2",
        "MAPPO": "#E45756",
    }
    fallback = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]
    return {label: palette.get(label, fallback[idx % len(fallback)]) for idx, label in enumerate(policy_labels)}


def _mean(values: List[float]) -> float:
    vals = [float(v) for v in values]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _jain_fairness(values: List[float]) -> float:
    vals = [float(v) for v in values if float(v) > 0.0]
    if not vals:
        return 0.0
    numerator = float(sum(vals)) ** 2
    denominator = float(len(vals)) * float(sum(v * v for v in vals))
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


def _build_qos_rows(
    per_run_rows: List[Dict[str, object]],
    *,
    served_threshold_mbps: float,
) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[int, int, str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in per_run_rows:
        key = (
            int(row["embb_users"]),
            int(row["urllc_users"]),
            str(row["policy"]),
            str(row["policy_label"]),
        )
        grouped[key].append(row)

    out_rows: List[Dict[str, object]] = []
    for (embb_users, urllc_users, policy, policy_label), group in sorted(grouped.items()):
        min_served_rates: List[float] = []
        p5_rates: List[float] = []
        jain_values: List[float] = []
        for row in group:
            rates = _parse_rate_list(row.get("embb_user_rates_after"))
            if rates:
                served_rates = [float(rate) for rate in rates if float(rate) + 1.0e-12 >= float(served_threshold_mbps)]
                min_served_rates.append(float(min(served_rates)) if served_rates else 0.0)
                p5_rates.append(float(np.percentile(served_rates, 5)) if served_rates else 0.0)
                jain_values.append(_jain_fairness(served_rates))
            else:
                p5_rates.append(0.0)
                jain_values.append(0.0)
        out_rows.append(
            {
                "embb_users": embb_users,
                "urllc_users": urllc_users,
                "policy": policy,
                "policy_label": policy_label,
                "embb_min_user_rate_mbps": _mean(min_served_rates),
                "embb_5th_percentile_mbps": _mean(p5_rates),
                "embb_jain_fairness": _mean(jain_values),
            }
        )
    return out_rows


def _plot_metric(
    plots_root: Path,
    rows: List[Dict[str, object]],
    metric_key: str,
    title: str,
    ylabel: str,
    out_name: str,
) -> Path:
    policy_labels = _policy_order(rows)
    color_map = _legend_style_map(policy_labels)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)
    for ax, embb_users in zip(axes, [10, 20, 30]):
        embb_rows = [row for row in rows if int(row["embb_users"]) == embb_users]
        urllc_values = sorted({int(row["urllc_users"]) for row in embb_rows})
        x = np.arange(len(urllc_values), dtype=float)
        width = 0.8 / max(len(policy_labels), 1)
        for idx, label in enumerate(policy_labels):
            values: List[float] = []
            for urllc_users in urllc_values:
                match = next(
                    row for row in embb_rows
                    if int(row["urllc_users"]) == urllc_users and str(row["policy_label"]) == label
                )
                values.append(float(match.get(metric_key, 0.0) or 0.0))
            offset = (idx - (len(policy_labels) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                values,
                width=width,
                color=color_map[label],
                edgecolor="black",
                linewidth=0.6,
                label=label,
            )
        ax.set_title(f"eMBB = {embb_users}")
        ax.set_xlabel("URLLC Users")
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in urllc_values])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=max(1, len(policy_labels)),
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.suptitle(title, y=1.08)
    fig.tight_layout()

    out_path = plots_root / out_name
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot combined QoS/fairness metrics by eMBB load.")
    parser.add_argument("plots_root", type=Path, help="Path to plots_bar_by_embb root.")
    parser.add_argument(
        "--served-threshold-mbps",
        type=float,
        default=2.0,
        help="Only eMBB users with rate >= this threshold are treated as served when computing the minimum served-user rate.",
    )
    args = parser.parse_args()

    plots_root = args.plots_root.expanduser().resolve()
    results_root = plots_root.parent
    per_run_path = results_root / "per_run_results.csv"
    rows = _read_rows(per_run_path)
    qos_rows = _build_qos_rows(rows, served_threshold_mbps=float(args.served_threshold_mbps))

    source_path = plots_root / "qos_fairness_source.csv"
    with source_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "embb_users",
                "urllc_users",
                "policy",
                "policy_label",
                "embb_min_user_rate_mbps",
                "embb_5th_percentile_mbps",
                "embb_jain_fairness",
            ],
        )
        writer.writeheader()
        writer.writerows(qos_rows)

    print(
        _plot_metric(
            plots_root,
            qos_rows,
            "embb_min_user_rate_mbps",
            f"Minimum Served eMBB User Rate (>= {float(args.served_threshold_mbps):.1f} Mbps)",
            "Rate (Mbps)",
            "embb_min_user_rate_bar_combined.png",
        )
    )
    print(
        _plot_metric(
            plots_root,
            qos_rows,
            "embb_5th_percentile_mbps",
            f"Served-Only 5th Percentile eMBB Rate (>= {float(args.served_threshold_mbps):.1f} Mbps)",
            "Rate (Mbps)",
            "embb_5th_percentile_bar_combined.png",
        )
    )
    print(
        _plot_metric(
            plots_root,
            qos_rows,
            "embb_jain_fairness",
            f"Served-Only Jain's Fairness Index (>= {float(args.served_threshold_mbps):.1f} Mbps)",
            "Jain Fairness",
            "embb_jain_bar_combined.png",
        )
    )


if __name__ == "__main__":
    main()
