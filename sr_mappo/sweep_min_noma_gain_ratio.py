import argparse
import json
from pathlib import Path

import numpy as np

from .analyze_simple_baseline_trends import _candidate_pool_upper_bound, _component_overrides
from .run_fixed_user_blocklength_compare import _build_policy_config
from .types import HybridAction, MODE_KEEP, MODE_OVERLAY
from .unified_policy_runner import (
    _build_env,
    _clone_cfg,
    _configure_eval_env,
    _enable_phase_a_joint_minrate_protection,
    _greedy_actions,
    _pure_superposition_actions,
    _random_policy_actions,
)


def _parse_int_list(raw: str) -> list[int]:
    return [int(part.strip()) for part in str(raw).split(",") if part.strip()]


def _parse_float_list(raw: str) -> list[float]:
    return [float(part.strip()) for part in str(raw).split(",") if part.strip()]


def _parse_scenarios(raw: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in str(raw).split(","):
        token = item.strip()
        if not token:
            continue
        embb, urllc = token.split(":")
        out.append((int(embb), int(urllc)))
    return out


def _build_eval_env(policy: str, embb_users: int, urllc_users: int, packet_bits: int, seed: int):
    cfg_dict = _build_policy_config(
        policy=policy,
        embb_users=embb_users,
        urllc_users=urllc_users,
        packet_bits=packet_bits,
        channel_uses=None,
        lambda_per_user=None,
        target_error_probability=None,
        mappo_checkpoint_path=None,
        geometry_profile=None,
        min_overlay_retention=None,
    )
    cfg = _clone_cfg(cfg_dict)
    _enable_phase_a_joint_minrate_protection(cfg)
    component_overrides = _component_overrides(cfg_dict)
    cfg.action.max_candidate_packets = max(
        int(getattr(cfg.action, "max_candidate_packets", 0) or 0),
        int(_candidate_pool_upper_bound(component_overrides)),
    )
    env = _build_env(cfg, component_overrides=component_overrides)
    env._eval_method_name = policy
    _configure_eval_env(env, total_load=None, mix_ratio=None, explicit_mix_weights=None)
    observations, _ = env.reset(seed=seed)
    return env, observations


def _keep_step(env, observations):
    joint_actions = {
        aid: HybridAction(mode=MODE_KEEP, packet_option=0, power_delta=0.0)
        for aid in env.agent_ids
    }
    resolved = {
        aid: env._raw_action_to_shielded_action(joint_actions[aid], observations[aid])
        for aid in env.agent_ids
    }
    return env.step(
        joint_actions,
        prebuilt_observations=observations,
        pre_resolved_actions=resolved,
    )


def _selector(policy: str, env, observations):
    if policy == "greedy":
        return _greedy_actions(env, observations)
    if policy == "pure_superposition":
        return _pure_superposition_actions(env, observations, "max_embb_sum_rate")
    raise ValueError(f"Unsupported deterministic selector policy: {policy}")


def _run_episode(
    policy: str,
    embb_users: int,
    urllc_users: int,
    packet_bits: int,
    seed: int,
    min_noma_gain_ratio: float,
    greedy_overlay_retention_threshold: float,
    pure_superposition_overlay_retention_threshold: float,
):
    env, observations = _build_eval_env(policy, embb_users, urllc_users, packet_bits, seed)
    env.algo_cfg.min_noma_gain_ratio = float(min_noma_gain_ratio)
    env.rl_cfg.env.greedy_hf_min_noma_gain_ratio_override = float(min_noma_gain_ratio)
    env.rl_cfg.env.compare_greedy_overlay_retention_threshold = float(greedy_overlay_retention_threshold)
    env.rl_cfg.env.compare_pure_superposition_overlay_retention_threshold = float(
        pure_superposition_overlay_retention_threshold
    )
    rng = np.random.default_rng(int(seed))

    overlay = 0
    total_decisions = 0

    while not bool(getattr(env, "episode_done", False)):
        planning_phase = all(
            bool(observations[aid].metadata.get("planning_phase", 0.0)) for aid in env.agent_ids
        )
        if planning_phase:
            observations, _rewards, dones, _infos = _keep_step(env, observations)
            if all(dones.values()):
                break
            continue

        if policy == "random_scheduler":
            joint_actions, resolved = _random_policy_actions(env, observations, rng)
        else:
            joint_actions = _selector(policy, env, observations)
            resolved = {
                aid: env._raw_action_to_shielded_action(joint_actions[aid], observations[aid])
                for aid in env.agent_ids
            }
        for action in resolved.values():
            total_decisions += 1
            if int(action.action.mode) == MODE_OVERLAY:
                overlay += 1
        observations, _rewards, dones, _infos = env.step(
            joint_actions,
            prebuilt_observations=observations,
            pre_resolved_actions=resolved,
        )
        if all(dones.values()):
            break

    summary = env.summarize_episode()
    embb_sum_rate_bps = float(
        summary.get(
            "embb_total_rate_after_puncture_deduction",
            summary.get("embb_total_rate", 0.0),
        )
        or 0.0
    )
    embb_sum_rate_mbps = float(embb_sum_rate_bps / 1.0e6)
    embb_blocked_users = int(
        round(
            float(summary.get("embb_user_count", 0.0) or 0.0)
            - float(
                summary.get(
                    "embb_served_users_eff",
                    summary.get("embb_served_users", 0.0),
                )
                or 0.0
            )
        )
    )
    blocked_packets = int(
        round(
            float(summary.get("active_packets", 0.0) or 0.0)
            - float(summary.get("scheduled_packets", 0.0) or 0.0)
        )
    )

    return {
        "overlay_count": int(overlay),
        "total_decisions": int(total_decisions),
        "overlay_ratio": float(overlay / total_decisions) if total_decisions else 0.0,
        "embb_sum_rate_mbps": embb_sum_rate_mbps,
        "embb_blocked_users": embb_blocked_users,
        "urllc_blocked_users": blocked_packets,
        "urllc_admitted_users": int(getattr(env, "num_packets", 0) or 0) - blocked_packets,
        "total_urllc_packets": int(getattr(env, "num_packets", 0) or 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep min_noma_gain_ratio for baseline overlay usage.")
    parser.add_argument("--policies", type=str, default="greedy,pure_superposition,random_scheduler")
    parser.add_argument("--scenarios", type=str, default="10:30,20:20,30:30")
    parser.add_argument("--seeds", type=str, default="17,43,59")
    parser.add_argument("--packet-bits", type=int, default=24)
    parser.add_argument("--gain-ratios", type=str, default="0,0.5,1.0")
    parser.add_argument("--greedy-overlay-retention-threshold", type=float, default=0.0)
    parser.add_argument("--pure-superposition-overlay-retention-threshold", type=float, default=0.0)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    policies = [part.strip() for part in str(args.policies).split(",") if part.strip()]
    scenarios = _parse_scenarios(args.scenarios)
    seeds = _parse_int_list(args.seeds)
    gain_ratios = _parse_float_list(args.gain_ratios)

    rows = []
    for policy in policies:
        for gain_ratio in gain_ratios:
            aggregate = {
                "overlay_count": 0,
                "total_decisions": 0,
                "embb_sum_rate_mbps_sum": 0.0,
                "embb_blocked_users_sum": 0,
                "urllc_blocked_users_sum": 0,
                "urllc_admitted_users_sum": 0,
                "episodes": 0,
            }
            for embb_users, urllc_users in scenarios:
                for seed in seeds:
                    metrics = _run_episode(
                        policy,
                        embb_users,
                        urllc_users,
                        int(args.packet_bits),
                        seed,
                        gain_ratio,
                        float(args.greedy_overlay_retention_threshold),
                        float(args.pure_superposition_overlay_retention_threshold),
                    )
                    row = {
                        "policy": policy,
                        "min_noma_gain_ratio": float(gain_ratio),
                        "embb_users": int(embb_users),
                        "urllc_users": int(urllc_users),
                        "seed": int(seed),
                        **metrics,
                    }
                    rows.append(row)
                    aggregate["overlay_count"] += int(metrics["overlay_count"])
                    aggregate["total_decisions"] += int(metrics["total_decisions"])
                    aggregate["embb_sum_rate_mbps_sum"] += float(metrics["embb_sum_rate_mbps"])
                    aggregate["embb_blocked_users_sum"] += int(metrics["embb_blocked_users"])
                    aggregate["urllc_blocked_users_sum"] += int(metrics["urllc_blocked_users"])
                    aggregate["urllc_admitted_users_sum"] += int(metrics["urllc_admitted_users"])
                    aggregate["episodes"] += 1

            episodes = max(int(aggregate["episodes"]), 1)
            rows.append(
                {
                    "policy": policy,
                    "min_noma_gain_ratio": float(gain_ratio),
                    "embb_users": -1,
                    "urllc_users": -1,
                    "seed": -1,
                    "overlay_count": int(aggregate["overlay_count"]),
                    "total_decisions": int(aggregate["total_decisions"]),
                    "overlay_ratio": float(aggregate["overlay_count"] / max(aggregate["total_decisions"], 1)),
                    "embb_sum_rate_mbps": float(aggregate["embb_sum_rate_mbps_sum"] / episodes),
                    "embb_blocked_users": float(aggregate["embb_blocked_users_sum"] / episodes),
                    "urllc_blocked_users": float(aggregate["urllc_blocked_users_sum"] / episodes),
                    "urllc_admitted_users": float(aggregate["urllc_admitted_users_sum"] / episodes),
                    "total_urllc_packets": -1,
                    "summary": True,
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"meta": vars(args), "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
