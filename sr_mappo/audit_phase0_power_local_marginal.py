from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .run_fixed_user_blocklength_compare import (
    _apply_channel_setting_env,
    _build_policy_config,
    _build_scene_id,
)
from .unified_policy_runner import _clone_cfg, _configure_eval_env, _load_mappo_model


def _parse_csv_floats(raw: str) -> List[float]:
    values: List[float] = []
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    if not values:
        raise ValueError("Expected at least one float scale value.")
    return values


def _restore_env(previous: Dict[str, str | None]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)


def _count_minrate_and_blocked(env, rates: np.ndarray) -> Dict[str, float]:
    safe_rates = np.asarray(rates, dtype=float).reshape(-1)
    min_rate = float(
        getattr(env.embb_cfg, "min_rate_per_user_bps", getattr(env.embb_cfg, "min_rate", 0.0)) or 0.0
    )
    if min_rate > 0.0:
        minrate_users = int(np.count_nonzero(safe_rates >= (min_rate - 1.0e-9)))
        blocked_users = int(np.count_nonzero(safe_rates < (min_rate - 1.0e-9)))
        partial_users = int(np.count_nonzero((safe_rates > 1.0e-9) & (safe_rates < (min_rate - 1.0e-9))))
    else:
        minrate_users = int(np.count_nonzero(safe_rates > 1.0e-9))
        blocked_users = int(np.count_nonzero(safe_rates <= 1.0e-9))
        partial_users = 0
    return {
        "minrate_users": float(minrate_users),
        "blocked_users": float(blocked_users),
        "partial_users": float(partial_users),
        "minrate_satisfaction_ratio": float(minrate_users / max(safe_rates.size, 1)),
    }


def _projection_metrics(env, projection: Dict[str, object], owner_idx: int) -> Dict[str, float]:
    rates = np.asarray(projection.get("rates", np.zeros(0, dtype=float)), dtype=float)
    base_rb_rates = np.asarray(
        projection.get("base_rb_rates_per_uav_rb", np.zeros((env.sys_cfg.num_uavs, env.sys_cfg.num_subcarriers), dtype=float)),
        dtype=float,
    )
    minrate_stats = _count_minrate_and_blocked(env, rates)
    return {
        "global_rate_mbps": float(projection.get("total_rate", 0.0) or 0.0) / 1.0e6,
        "owner_user_rate_mbps": float(rates[int(owner_idx)] if 0 <= int(owner_idx) < rates.size else 0.0) / 1.0e6,
        "total_power_w": float(projection.get("total_power", 0.0) or 0.0),
        "mean_intercell_over_noise": float(
            env._phase0_mean_intercell_power_for_owner_map(
                env._effective_owner_map(np.asarray(env.owner_per_uav_rb, dtype=int)) if env.owner_per_uav_rb is not None else None,
                env.embb_power_scale_per_uav_rb,
            )
            / max(float(env.sys_cfg.noise_power), 1.0e-15)
        ) if env.owner_per_uav_rb is not None else 0.0,
        "selected_cell_base_rate_mbps": float(base_rb_rates[int(env._audit_uav_idx), int(env._audit_rb_idx)] if base_rb_rates.size else 0.0) / 1.0e6,
        **minrate_stats,
    }


def _projection_metrics_for_trial(
    env,
    owner_map: np.ndarray,
    power_scale: np.ndarray,
    owner_idx: int,
    uav_idx: int,
    rb_idx: int,
) -> Dict[str, float]:
    projection = env._project_embb_baseline_from_owner_map(owner_map, power_scale)
    rates = np.asarray(projection.get("rates", np.zeros(0, dtype=float)), dtype=float)
    base_rb_rates = np.asarray(
        projection.get("base_rb_rates_per_uav_rb", np.zeros((env.sys_cfg.num_uavs, env.sys_cfg.num_subcarriers), dtype=float)),
        dtype=float,
    )
    minrate_stats = _count_minrate_and_blocked(env, rates)
    return {
        "global_rate_mbps": float(projection.get("total_rate", 0.0) or 0.0) / 1.0e6,
        "owner_user_rate_mbps": float(rates[int(owner_idx)] if 0 <= int(owner_idx) < rates.size else 0.0) / 1.0e6,
        "total_power_w": float(projection.get("total_power", 0.0) or 0.0),
        "mean_intercell_over_noise": float(
            env._phase0_mean_intercell_power_for_owner_map(owner_map, power_scale)
            / max(float(env.sys_cfg.noise_power), 1.0e-15)
        ),
        "selected_cell_base_rate_mbps": float(base_rb_rates[int(uav_idx), int(rb_idx)] if base_rb_rates.size else 0.0) / 1.0e6,
        **minrate_stats,
    }


def _pick_default_cell(env, owner_map: np.ndarray, power_scale: np.ndarray) -> tuple[int, int]:
    projection = env._project_embb_baseline_from_owner_map(owner_map, power_scale)
    base_rb_rates = np.asarray(
        projection.get("base_rb_rates_per_uav_rb", np.zeros((env.sys_cfg.num_uavs, env.sys_cfg.num_subcarriers), dtype=float)),
        dtype=float,
    )
    mask = np.asarray(owner_map, dtype=int) >= 0
    if np.any(mask):
        masked_rates = np.where(mask, base_rb_rates, -1.0)
        flat_idx = int(np.argmax(masked_rates))
        return int(flat_idx // owner_map.shape[1]), int(flat_idx % owner_map.shape[1])
    return 0, 0


def run_local_marginal_audit(
    *,
    checkpoint_path: str,
    embb_users: int,
    urllc_users: int,
    packet_bits: int,
    seed: int,
    scales: List[float],
    uav_idx: Optional[int] = None,
    rb_idx: Optional[int] = None,
) -> Dict[str, object]:
    scene_id = _build_scene_id(
        embb_users=int(embb_users),
        urllc_users=int(urllc_users),
        packet_bits=int(packet_bits),
        channel_setting_index=int(seed),
        share_scene_across_packet_bits=True,
        share_scene_across_urllc_users=False,
        urllc_scene_anchor=int(urllc_users),
    )
    cfg_dict = _build_policy_config(
        policy="mappo",
        embb_users=int(embb_users),
        urllc_users=int(urllc_users),
        packet_bits=int(packet_bits),
        channel_uses=None,
        lambda_per_user=None,
        target_error_probability=None,
        mappo_checkpoint_path=checkpoint_path,
        geometry_profile=None,
        min_overlay_retention=None,
        nested_urllc_subset_from_max=False,
        nested_max_urllc_users=None,
    )
    cfg = _clone_cfg(cfg_dict)
    component_overrides = {
        name: dict(cfg_dict.get(name, {}) or {})
        for name in ("system", "simulation", "algorithm", "urllc", "embb")
    }

    env_backup = _apply_channel_setting_env(scene_id)
    try:
        env, _model = _load_mappo_model(cfg, checkpoint_path, component_overrides=component_overrides)
        _configure_eval_env(env, total_load=None, mix_ratio=None, explicit_mix_weights=None)
        env.reset(seed=int(seed))

        snapshot_owner = np.asarray(env.phase0_snapshot_owner_per_uav_rb, dtype=int).copy()
        snapshot_scale = np.ones_like(snapshot_owner, dtype=float)
        if uav_idx is None or rb_idx is None:
            picked_uav, picked_rb = _pick_default_cell(env, snapshot_owner, snapshot_scale)
        else:
            picked_uav, picked_rb = int(uav_idx), int(rb_idx)
        picked_uav = int(np.clip(picked_uav, 0, snapshot_owner.shape[0] - 1))
        picked_rb = int(np.clip(picked_rb, 0, snapshot_owner.shape[1] - 1))
        owner_idx = int(snapshot_owner[picked_uav, picked_rb])

        env._audit_uav_idx = int(picked_uav)
        env._audit_rb_idx = int(picked_rb)
        base_metrics = _projection_metrics_for_trial(
            env,
            snapshot_owner,
            snapshot_scale,
            owner_idx=owner_idx,
            uav_idx=picked_uav,
            rb_idx=picked_rb,
        )

        trials: List[Dict[str, float]] = []
        for scale in scales:
            trial_scale = np.asarray(snapshot_scale, dtype=float).copy()
            trial_scale[picked_uav, picked_rb] = float(scale)
            effective_trial_scale = env._effective_phase0_power_scale_per_uav_rb(
                owner_per_uav_rb=snapshot_owner,
                power_scale_per_uav_rb=trial_scale,
            )
            applied_scale = float(
                np.asarray(effective_trial_scale, dtype=float)[picked_uav, picked_rb]
            ) if effective_trial_scale is not None else float(trial_scale[picked_uav, picked_rb])
            trial = _projection_metrics_for_trial(
                env,
                snapshot_owner,
                trial_scale,
                owner_idx=owner_idx,
                uav_idx=picked_uav,
                rb_idx=picked_rb,
            )
            trial.update(
                {
                    "target_scale": float(scale),
                    "applied_scale": float(applied_scale),
                    "scale_was_projected": bool(abs(float(applied_scale) - float(scale)) > 1.0e-9),
                    "delta_global_rate_mbps": float(trial["global_rate_mbps"] - base_metrics["global_rate_mbps"]),
                    "delta_owner_user_rate_mbps": float(trial["owner_user_rate_mbps"] - base_metrics["owner_user_rate_mbps"]),
                    "delta_total_power_w": float(trial["total_power_w"] - base_metrics["total_power_w"]),
                    "delta_mean_intercell_over_noise": float(
                        trial["mean_intercell_over_noise"] - base_metrics["mean_intercell_over_noise"]
                    ),
                    "delta_minrate_users": float(trial["minrate_users"] - base_metrics["minrate_users"]),
                    "delta_blocked_users": float(trial["blocked_users"] - base_metrics["blocked_users"]),
                    "delta_partial_users": float(trial["partial_users"] - base_metrics["partial_users"]),
                }
            )
            trials.append(trial)

        return {
            "audit_type": "phase0_power_local_marginal",
            "checkpoint_path": str(Path(checkpoint_path).resolve()),
            "scene_id": str(scene_id),
            "embb_users": int(embb_users),
            "urllc_users": int(urllc_users),
            "packet_bits": int(packet_bits),
            "seed": int(seed),
            "uav_idx": int(picked_uav),
            "rb_idx": int(picked_rb),
            "owner_idx": int(owner_idx),
            "base_scale": 1.0,
            "base_metrics": base_metrics,
            "trials": trials,
        }
    finally:
        _restore_env(env_backup)


def main() -> int:
    parser = argparse.ArgumentParser(description="Local single-UAV/RB marginal Phase-0 power audit on snapshot baseline.")
    parser.add_argument("--checkpoint", required=True, help="Path to MAPPO checkpoint.")
    parser.add_argument("--embb-users", type=int, required=True)
    parser.add_argument("--urllc-users", type=int, required=True)
    parser.add_argument("--packet-bits", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scales", type=str, default="0.70,0.80,0.90,0.95,0.975,1.00")
    parser.add_argument("--uav-idx", type=int, default=None)
    parser.add_argument("--rb-idx", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    payload = run_local_marginal_audit(
        checkpoint_path=str(args.checkpoint),
        embb_users=int(args.embb_users),
        urllc_users=int(args.urllc_users),
        packet_bits=int(args.packet_bits),
        seed=int(args.seed),
        scales=_parse_csv_floats(args.scales),
        uav_idx=args.uav_idx,
        rb_idx=args.rb_idx,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PHASE0-POWER-LOCAL-MARGINAL] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
