from __future__ import annotations

import argparse
import json
import os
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


def _parse_csv_ints(raw: str) -> List[int]:
    values: List[int] = []
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    if not values:
        raise ValueError("Expected at least one integer value.")
    return values


def _restore_env(previous: Dict[str, str | None]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)


def _episode_phase0_scale_record(env) -> Dict[str, object]:
    requested = np.asarray(
        getattr(
            env,
            "phase0_requested_power_scale_per_uav_rb",
            np.ones((env.sys_cfg.num_uavs, env.sys_cfg.num_subcarriers), dtype=float),
        ),
        dtype=float,
    )
    raw = np.asarray(
        getattr(
            env,
            "phase0_raw_power_action_per_uav_rb",
            np.zeros((env.sys_cfg.num_uavs, env.sys_cfg.num_subcarriers), dtype=float),
        ),
        dtype=float,
    )
    effective = env._effective_phase0_power_scale_per_uav_rb(
        owner_per_uav_rb=env.owner_per_uav_rb,
        power_scale_per_uav_rb=env.embb_power_scale_per_uav_rb,
    )
    if effective is None:
        effective = np.ones_like(requested, dtype=float)
    else:
        effective = np.asarray(effective, dtype=float)

    scale_min = float(getattr(env.rl_cfg.env, "embb_power_scale_min", 0.0) or 0.0)
    scale_max = float(getattr(env.rl_cfg.env, "embb_power_scale_max", 1.0) or 1.0)
    if bool(env._phase0_user_budget_weight_enabled()) or bool(getattr(env, "_phase0_bounded_scale_enabled", lambda: False)()):
        preclip_requested = np.asarray(raw, dtype=float).copy()
    else:
        delta_limit = float(getattr(env.rl_cfg.action, "embb_power_delta_limit", 0.0) or 0.0)
        preclip_requested = 1.0 + float(delta_limit) * np.clip(np.asarray(raw, dtype=float), -1.0, 1.0)
    return {
        "raw": raw,
        "preclip_requested": preclip_requested,
        "requested": requested,
        "effective": effective,
        "scale_min": scale_min,
        "scale_max": scale_max,
        "floor_hit_ratio": float(getattr(env, "phase0_power_floor_hit_count", 0.0) / max(getattr(env, "planning_total_decisions", 1), 1)),
        "cap_hit_ratio": float(getattr(env, "phase0_power_cap_hit_count", 0.0) / max(getattr(env, "planning_total_decisions", 1), 1)),
        "clip_ratio": float(getattr(env, "phase0_power_clip_count", 0.0) / max(getattr(env, "planning_total_decisions", 1), 1)),
    }


def _run_episode_collect_phase0_scales(env, model, *, seed: int, deterministic: bool) -> Dict[str, object]:
    observations, _info = env.reset(seed=int(seed))
    actor_hidden, critic_hidden = model.initial_state(batch_size=len(env.agent_ids), device=model.power_log_std.device)
    done = False

    while not done:
        joint_actions, actor_hidden, critic_hidden = _policy_actions(
            env,
            model,
            observations,
            actor_hidden,
            critic_hidden,
            deterministic=bool(deterministic),
        )
        observations, _rewards, dones, _infos = env.step(joint_actions)
        done = all(dones.values())

    return _episode_phase0_scale_record(env)


def _flatten_samples(records: List[Dict[str, object]], key: str) -> np.ndarray:
    mats: List[np.ndarray] = []
    for record in records:
        value = np.asarray(record.get(key, np.zeros((0,), dtype=float)), dtype=float)
        if value.size > 0:
            mats.append(value.reshape(-1))
    if not mats:
        return np.zeros((0,), dtype=float)
    return np.concatenate(mats, axis=0)


def _stats(values: np.ndarray, *, lower: float | None = None, upper: float | None = None) -> Dict[str, object]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p5": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "lower_bound_ratio": 0.0,
            "upper_bound_ratio": 0.0,
            "histogram": {"bin_edges": [], "counts": []},
        }

    bin_edges = np.linspace(float(np.min(arr)), float(np.max(arr)), num=11)
    if np.allclose(bin_edges[0], bin_edges[-1]):
        bin_edges = np.linspace(float(bin_edges[0]) - 1.0e-6, float(bin_edges[-1]) + 1.0e-6, num=11)
    counts, edges = np.histogram(arr, bins=bin_edges)
    lower_ratio = float(np.mean(np.isclose(arr, float(lower), atol=1.0e-9))) if lower is not None else 0.0
    upper_ratio = float(np.mean(np.isclose(arr, float(upper), atol=1.0e-9))) if upper is not None else 0.0

    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p5": float(np.percentile(arr, 5.0)),
        "p50": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "lower_bound_ratio": lower_ratio,
        "upper_bound_ratio": upper_ratio,
        "histogram": {
            "bin_edges": [float(x) for x in edges.tolist()],
            "counts": [int(x) for x in counts.tolist()],
        },
    }


def run_policy_distribution_audit(
    *,
    checkpoint_path: str,
    embb_users: List[int],
    urllc_users: List[int],
    packet_bits: int,
    seeds: List[int],
    deterministic: bool,
) -> Dict[str, object]:
    episode_records: List[Dict[str, object]] = []
    scenarios: List[Dict[str, object]] = []
    global_scale_min = None
    global_scale_max = None

    for embb in embb_users:
        for urllc in urllc_users:
            for seed in seeds:
                scene_id = _build_scene_id(
                    embb_users=int(embb),
                    urllc_users=int(urllc),
                    packet_bits=int(packet_bits),
                    channel_setting_index=int(seed),
                    share_scene_across_packet_bits=True,
                    share_scene_across_urllc_users=False,
                    urllc_scene_anchor=int(urllc),
                )
                cfg_dict = _build_policy_config(
                    policy="mappo",
                    embb_users=int(embb),
                    urllc_users=int(urllc),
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
                    record = _run_episode_collect_phase0_scales(
                        env,
                        model,
                        seed=int(seed),
                        deterministic=bool(deterministic),
                    )
                finally:
                    _restore_env(env_backup)

                global_scale_min = float(record["scale_min"]) if global_scale_min is None else min(global_scale_min, float(record["scale_min"]))
                global_scale_max = float(record["scale_max"]) if global_scale_max is None else max(global_scale_max, float(record["scale_max"]))

                episode_records.append(record)
                scenarios.append(
                    {
                        "embb_users": int(embb),
                        "urllc_users": int(urllc),
                        "packet_bits": int(packet_bits),
                        "seed": int(seed),
                        "scene_id": str(scene_id),
                        "requested_scale_mean": float(np.mean(record["requested"])),
                        "effective_scale_mean": float(np.mean(record["effective"])),
                        "effective_scale_std": float(np.std(record["effective"])),
                        "clip_ratio": float(record["clip_ratio"]),
                        "floor_hit_ratio": float(record["floor_hit_ratio"]),
                        "cap_hit_ratio": float(record["cap_hit_ratio"]),
                    }
                )

    requested = _flatten_samples(episode_records, "requested")
    preclip_requested = _flatten_samples(episode_records, "preclip_requested")
    effective = _flatten_samples(episode_records, "effective")
    raw = _flatten_samples(episode_records, "raw")

    return {
        "audit_type": "phase0_power_policy_distribution",
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "embb_users": [int(x) for x in embb_users],
        "urllc_users": [int(x) for x in urllc_users],
        "packet_bits": int(packet_bits),
        "seeds": [int(x) for x in seeds],
        "deterministic": bool(deterministic),
        "effective_scale_min": float(global_scale_min if global_scale_min is not None else 0.0),
        "effective_scale_max": float(global_scale_max if global_scale_max is not None else 1.0),
        "scenario_summaries": scenarios,
        "raw_action_stats": _stats(raw),
        "preclip_requested_scale_stats": _stats(
            preclip_requested,
            lower=float(global_scale_min if global_scale_min is not None else 0.0),
            upper=float(global_scale_max if global_scale_max is not None else 1.0),
        ),
        "requested_scale_stats": _stats(
            requested,
            lower=float(global_scale_min if global_scale_min is not None else 0.0),
            upper=float(global_scale_max if global_scale_max is not None else 1.0),
        ),
        "effective_scale_stats": _stats(
            effective,
            lower=float(global_scale_min if global_scale_min is not None else 0.0),
            upper=float(global_scale_max if global_scale_max is not None else 1.0),
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Phase-0 eMBB power-scale output distribution for a trained policy.")
    parser.add_argument("--checkpoint", required=True, help="Path to MAPPO checkpoint.")
    parser.add_argument("--embb-users", type=str, default="10", help="Comma-separated eMBB user counts.")
    parser.add_argument("--urllc-users", type=str, default="10,20,30", help="Comma-separated URLLC user counts.")
    parser.add_argument("--packet-bits", type=int, default=24)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46", help="Comma-separated seeds.")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy instead of deterministic.")
    parser.add_argument("--out", required=True, help="JSON output path.")
    args = parser.parse_args()

    payload = run_policy_distribution_audit(
        checkpoint_path=str(args.checkpoint),
        embb_users=_parse_csv_ints(args.embb_users),
        urllc_users=_parse_csv_ints(args.urllc_users),
        packet_bits=int(args.packet_bits),
        seeds=_parse_csv_ints(args.seeds),
        deterministic=not bool(args.stochastic),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PHASE0-POWER-POLICY-DISTRIBUTION] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
