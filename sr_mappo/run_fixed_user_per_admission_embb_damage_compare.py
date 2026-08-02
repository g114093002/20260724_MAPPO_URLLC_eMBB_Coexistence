from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from typing import Dict, List

import numpy as np

from .run_fixed_user_blocklength_compare import (
    DEFAULT_MAPPO_CHECKPOINT,
    _apply_channel_setting_env,
    _build_policy_config,
    _build_scene_id,
    _derive_episode_seed,
    _restore_env,
)
from .unified_policy_runner import run_policy


POLICY_LABELS = {
    "greedy": "Greedy",
    "mappo": "MAPPO",
    "pure_puncturing": "Pure Puncturing",
    "pure_superposition": "Pure Superposition",
    "random_scheduler": "Random Scheduler",
}


def _write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _merge_fieldnames(rows: List[Dict[str, object]], preferred: List[str]) -> List[str]:
    ordered: List[str] = []
    seen = set()
    for name in preferred:
        if name not in seen:
            ordered.append(name)
            seen.add(name)
    for row in rows:
        for key in row.keys():
            key_str = str(key)
            if key_str not in seen:
                ordered.append(key_str)
                seen.add(key_str)
    return ordered


def _parse_csv_ints(raw: str) -> List[int]:
    values: List[int] = []
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(round(float(token))))
    if not values:
        raise ValueError("Expected at least one integer value.")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-admission eMBB damage logging for fixed eMBB/URLLC user settings."
    )
    parser.add_argument(
        "--policies",
        default="greedy,mappo,pure_puncturing,pure_superposition,random_scheduler",
    )
    parser.add_argument("--embb-users", type=int, required=True)
    parser.add_argument("--urllc-users", type=int, required=True)
    parser.add_argument("--packet-bits", type=int, default=24)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--episodes-per-channel-setting", type=int, default=5)
    parser.add_argument("--channel-uses", type=int, default=24)
    parser.add_argument("--target-error-probability", type=float, default=1e-5)
    parser.add_argument("--lambda-per-user", type=float, default=None)
    parser.add_argument("--mappo-checkpoint", default=str(DEFAULT_MAPPO_CHECKPOINT))
    parser.add_argument("--geometry-profile", default=None)
    parser.add_argument("--min-overlay-retention", type=float, default=None)
    parser.add_argument("--out-dir", default="sr_mappo/results/fixed_user_per_admission_embb_damage_compare")
    args = parser.parse_args()

    policies = [item.strip() for item in str(args.policies).split(",") if item.strip()]
    seeds = _parse_csv_ints(str(args.seeds))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    admitted_counts_by_method: Dict[str, float] = {}
    total_runs = max(len(policies), 1) * max(len(seeds), 1) * max(int(args.episodes_per_channel_setting), 1)
    completed_runs = 0

    embb_users = int(args.embb_users)
    urllc_users = int(args.urllc_users)
    packet_bits = int(args.packet_bits)
    episode_count = max(int(args.episodes_per_channel_setting), 1)

    for policy in policies:
        label = POLICY_LABELS.get(policy, policy)
        method_samples: List[Dict[str, object]] = []
        admitted_total = 0.0
        for seed in seeds:
            scene_id = _build_scene_id(
                embb_users=embb_users,
                urllc_users=urllc_users,
                packet_bits=packet_bits,
                channel_setting_index=int(seed),
                share_scene_across_packet_bits=True,
            )
            previous_env = _apply_channel_setting_env(scene_id)
            try:
                for episode_index in range(1, episode_count + 1):
                    episode_seed = _derive_episode_seed(int(seed), int(episode_index))
                    print(
                        "[FIXED-PER-ADMISSION-DAMAGE] "
                        f"{completed_runs + 1}/{total_runs} "
                        f"policy={policy} seed={seed} ep={episode_index}/{episode_count} "
                        f"eMBB={embb_users} URLLC={urllc_users} bits={packet_bits}"
                    )
                    cfg = _build_policy_config(
                        policy="mappo" if policy == "mappo" else policy,
                        embb_users=embb_users,
                        urllc_users=urllc_users,
                        packet_bits=packet_bits,
                        channel_uses=int(args.channel_uses) if int(args.channel_uses) > 0 else None,
                        lambda_per_user=float(args.lambda_per_user) if args.lambda_per_user is not None else None,
                        target_error_probability=float(args.target_error_probability),
                        mappo_checkpoint_path=str(args.mappo_checkpoint),
                        geometry_profile=args.geometry_profile,
                        min_overlay_retention=args.min_overlay_retention,
                    )
                    result = run_policy(policy, cfg, int(episode_seed))
                    admitted_total += float(result.get("admitted_urllc_count", 0.0) or 0.0)
                    for row in list(result.get("per_admission_embb_damage_samples", []) or []):
                        fixed = dict(row)
                        fixed["method"] = label
                        fixed["base_seed"] = int(seed)
                        fixed["episode_index"] = int(episode_index)
                        fixed["episode_seed"] = int(episode_seed)
                        fixed["embb_users"] = int(embb_users)
                        fixed["urllc_users"] = int(urllc_users)
                        fixed["packet_bits"] = int(packet_bits)
                        fixed["mother_topology_id"] = str(scene_id)
                        method_samples.append(fixed)
                        sample_rows.append(fixed)
                    completed_runs += 1
            finally:
                _restore_env(previous_env)

        admitted_counts_by_method[label] = admitted_total
        losses = [float(row["embb_rate_loss_due_to_action"]) for row in method_samples]
        summary_rows.append(
            {
                "method": label,
                "num_admitted_samples": len(method_samples),
                "mean_embb_rate_loss_per_admission": float(np.mean(losses)) if losses else 0.0,
                "median_embb_rate_loss_per_admission": float(median(losses)) if losses else 0.0,
                "p90_embb_rate_loss_per_admission": float(np.percentile(np.asarray(losses, dtype=float), 90)) if losses else 0.0,
                "std_embb_rate_loss_per_admission": float(np.std(np.asarray(losses, dtype=float), ddof=1)) if len(losses) > 1 else 0.0,
                "total_embb_rate_loss_due_to_admitted_urllc": float(np.sum(losses)) if losses else 0.0,
                "admitted_urllc_count_sum": float(admitted_total),
            }
        )

    sample_fields_preferred = [
        "method",
        "base_seed",
        "episode_index",
        "episode_seed",
        "embb_users",
        "urllc_users",
        "packet_bits",
        "mother_topology_id",
        "seed",
        "episode",
        "decision_step",
        "selected_packet_id",
        "selected_uav",
        "selected_rb",
        "selected_embb_owner",
        "selected_mode",
        "urllc_sinr",
        "gamma_th",
        "urllc_reliability_satisfied",
        "embb_sum_rate_before_action",
        "embb_sum_rate_after_action",
        "embb_rate_loss_due_to_action",
        "owner_rate_before",
        "owner_rate_after",
        "owner_minrate_margin",
        "owner_minrate_ok",
        "owner_service_ok",
        "sic_margin",
    ]
    summary_fields_preferred = [
        "method",
        "num_admitted_samples",
        "mean_embb_rate_loss_per_admission",
        "median_embb_rate_loss_per_admission",
        "p90_embb_rate_loss_per_admission",
        "std_embb_rate_loss_per_admission",
        "total_embb_rate_loss_due_to_admitted_urllc",
        "admitted_urllc_count_sum",
    ]
    sample_fields = _merge_fieldnames(sample_rows, sample_fields_preferred)
    summary_fields = _merge_fieldnames(summary_rows, summary_fields_preferred)
    samples_csv = out_dir / "per_admission_embb_damage_samples.csv"
    summary_csv = out_dir / "per_admission_embb_damage_summary.csv"
    _write_csv(samples_csv, sample_rows, sample_fields)
    _write_csv(summary_csv, summary_rows, summary_fields)

    meta = {
        "embb_users": embb_users,
        "urllc_users": urllc_users,
        "packet_bits": packet_bits,
        "channel_uses": int(args.channel_uses),
        "target_error_probability": float(args.target_error_probability),
        "policies": policies,
        "seeds": seeds,
        "episodes_per_channel_setting": episode_count,
        "samples_csv": str(samples_csv),
        "summary_csv": str(summary_csv),
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[FIXED-PER-ADMISSION-DAMAGE] wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
