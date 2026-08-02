from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np

from .evaluate import _policy_actions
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
    import os

    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)


def _effective_embb_rate_mbps(summary: Dict[str, float]) -> float:
    return float(
        summary.get(
            "embb_total_rate_after_puncture_deduction",
            summary.get("embb_rate_after_local_puncture_deduction", summary.get("embb_total_rate", 0.0)),
        )
        or 0.0
    ) / 1.0e6


def _target_scale_to_action_value(env, target_scale: float) -> float:
    if bool(env._phase0_user_budget_weight_enabled()):
        return float(np.clip(target_scale, 0.0, 1.0))
    if bool(getattr(env, "_phase0_bounded_scale_enabled", lambda: False)()):
        scale_min = float(getattr(env.rl_cfg.env, "embb_power_scale_min", 0.0) or 0.0)
        scale_max = float(getattr(env.rl_cfg.env, "embb_power_scale_max", 1.0) or 1.0)
        return float(np.clip(target_scale, scale_min, scale_max))
    delta_limit = float(getattr(env.rl_cfg.action, "embb_power_delta_limit", 0.0) or 0.0)
    if delta_limit <= 1.0e-9:
        return 0.0
    return float(np.clip((float(target_scale) - 1.0) / delta_limit, -1.0, 1.0))


def _run_episode_with_phase0_power_override(env, model, *, seed: int, target_scale: float) -> Dict[str, float]:
    observations, _info = env.reset(seed=int(seed))
    actor_hidden, critic_hidden = model.initial_state(batch_size=len(env.agent_ids), device=model.power_log_std.device)
    done = False
    total_team_reward = 0.0

    while not done:
        joint_actions, actor_hidden, critic_hidden = _policy_actions(
            env,
            model,
            observations,
            actor_hidden,
            critic_hidden,
            deterministic=True,
        )
        planning_phase = all(
            bool(observations[agent_id].metadata.get("planning_phase", 0.0))
            for agent_id in env.agent_ids
        )
        if planning_phase:
            override_value = _target_scale_to_action_value(env, float(target_scale))
            for agent_id in env.agent_ids:
                joint_actions[agent_id].embb_power_delta = float(override_value)
        observations, _rewards, dones, infos = env.step(joint_actions)
        ref_info = infos[env.agent_ids[0]]
        total_team_reward += float(ref_info.get("team_reward", 0.0) or 0.0)
        done = all(dones.values())

    summary = dict(env.summarize_episode())
    summary["team_reward_accumulated"] = float(total_team_reward)
    return summary


def run_power_sweep(
    *,
    checkpoint_path: str,
    embb_users: int,
    urllc_users: int,
    packet_bits: int,
    seed: int,
    scales: List[float],
    share_scene_across_packet_bits: bool = True,
) -> Dict[str, object]:
    scene_id = _build_scene_id(
        embb_users=int(embb_users),
        urllc_users=int(urllc_users),
        packet_bits=int(packet_bits),
        channel_setting_index=int(seed),
        share_scene_across_packet_bits=bool(share_scene_across_packet_bits),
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
        env, model = _load_mappo_model(cfg, checkpoint_path, component_overrides=component_overrides)
        _configure_eval_env(env, total_load=None, mix_ratio=None, explicit_mix_weights=None)
        results: List[Dict[str, float]] = []
        for scale in scales:
            summary = _run_episode_with_phase0_power_override(
                env,
                model,
                seed=int(seed),
                target_scale=float(scale),
            )
            results.append(
                {
                    "target_scale": float(scale),
                    "team_reward": float(summary.get("team_reward_accumulated", 0.0) or 0.0),
                    "embb_sum_rate_mbps": float(_effective_embb_rate_mbps(summary)),
                    "urllc_admission": float(summary.get("admission", 0.0) or 0.0),
                    "urllc_admitted_packets": float(summary.get("admitted_packets", 0.0) or 0.0),
                    "urllc_active_packets": float(summary.get("active_packets", 0.0) or 0.0),
                    "phase0_blocked_users": float(summary.get("phase0_blocked_users", 0.0) or 0.0),
                    "phase0_partial_minrate_users": float(summary.get("phase0_partial_minrate_users", 0.0) or 0.0),
                    "final_blocked_users": float(summary.get("final_blocked_users", 0.0) or 0.0),
                    "phaseA_newly_blocked_users": float(summary.get("phaseA_newly_blocked_users", 0.0) or 0.0),
                    "total_power_w": float(summary.get("total_power", 0.0) or 0.0),
                    "phase0_snapshot_embb_total_power": float(summary.get("phase0_snapshot_embb_total_power", 0.0) or 0.0),
                    "phase0_executed_embb_total_power": float(summary.get("phase0_executed_embb_total_power", 0.0) or 0.0),
                    "phase0_power_requested_scale_mean": float(summary.get("phase0_power_requested_scale_mean", 0.0) or 0.0),
                    "phase0_power_effective_scale_mean": float(summary.get("phase0_power_effective_scale_mean", 0.0) or 0.0),
                    "phase0_power_effective_scale_std": float(summary.get("phase0_power_effective_scale_std", 0.0) or 0.0),
                    "phase0_power_request_vs_effective_l1_mean": float(
                        summary.get("phase0_power_request_vs_effective_l1_mean", 0.0) or 0.0
                    ),
                }
            )
        return {
            "audit_type": "phase0_power_sweep",
            "checkpoint_path": str(Path(checkpoint_path).resolve()),
            "scene_id": str(scene_id),
            "embb_users": int(embb_users),
            "urllc_users": int(urllc_users),
            "packet_bits": int(packet_bits),
            "seed": int(seed),
            "results": results,
        }
    finally:
        _restore_env(env_backup)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit final objective sensitivity to Phase-0 power override.")
    parser.add_argument("--checkpoint", required=True, help="Path to MAPPO checkpoint.")
    parser.add_argument("--embb-users", type=int, required=True)
    parser.add_argument("--urllc-users", type=int, required=True)
    parser.add_argument("--packet-bits", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scales", type=str, default="0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    payload = run_power_sweep(
        checkpoint_path=str(args.checkpoint),
        embb_users=int(args.embb_users),
        urllc_users=int(args.urllc_users),
        packet_bits=int(args.packet_bits),
        seed=int(args.seed),
        scales=_parse_csv_floats(args.scales),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PHASE0-POWER-SWEEP] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
