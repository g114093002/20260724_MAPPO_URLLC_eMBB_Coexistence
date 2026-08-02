import argparse
import json
from pathlib import Path

import numpy as np

from .analyze_simple_baseline_trends import _candidate_pool_upper_bound, _component_overrides
from .run_fixed_user_blocklength_compare import _build_policy_config
from .types import HybridAction, MODE_KEEP, MODE_OVERLAY, MODE_PUNCTURE
from .unified_policy_runner import (
    _build_env,
    _clone_cfg,
    _configure_eval_env,
    _enable_phase_a_joint_minrate_protection,
    _greedy_actions,
    _pure_superposition_actions,
)


def _parse_int_list(raw: str) -> list[int]:
    return [int(part.strip()) for part in str(raw).split(",") if part.strip()]


def _parse_scenarios(raw: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in str(raw).split(","):
        token = item.strip()
        if not token:
            continue
        embb, urllc = token.split(":")
        out.append((int(embb), int(urllc)))
    return out


def _parse_float_list(raw: str) -> list[float]:
    return [float(part.strip()) for part in str(raw).split(",") if part.strip()]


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
    raise ValueError(f"Unsupported policy: {policy}")


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _gain_ratio_stats(policy: str, scenarios: list[tuple[int, int]], seeds: list[int], packet_bits: int):
    infeasible_due_to_gain_ratio: list[float] = []
    overlay_feasible: list[float] = []
    min_noma_gain_ratio: float | None = None

    for embb_users, urllc_users in scenarios:
        for seed in seeds:
            env, observations = _build_eval_env(policy, embb_users, urllc_users, packet_bits, seed)
            if min_noma_gain_ratio is None:
                min_noma_gain_ratio = float(env.algo_cfg.min_noma_gain_ratio)
            while not bool(getattr(env, "episode_done", False)):
                planning_phase = all(
                    bool(observations[aid].metadata.get("planning_phase", 0.0)) for aid in env.agent_ids
                )
                if planning_phase:
                    observations, _rewards, dones, _infos = _keep_step(env, observations)
                    if all(dones.values()):
                        break
                    continue

                minislot, rb = env._current_cell()
                for uav_idx in range(env.sys_cfg.num_uavs):
                    raw_candidates = env._enumerate_candidates_for_cell(uav_idx, rb, minislot)
                    for candidate in raw_candidates:
                        trace = list(getattr(candidate, "overlay_search_trace", []) or [])
                        if bool(getattr(candidate, "cause_gain_ratio_unqualified", False)):
                            for row in trace:
                                if str(row.get("first_failed_gate", "")) == "gain_ratio":
                                    infeasible_due_to_gain_ratio.append(float(row.get("gain_ratio", 0.0) or 0.0))
                        if bool(getattr(candidate, "overlay_feasible", False)):
                            selected_rows = [row for row in trace if bool(row.get("selected_as_best", False))]
                            if selected_rows:
                                overlay_feasible.append(float(selected_rows[-1].get("gain_ratio", 0.0) or 0.0))
                            elif trace:
                                overlay_feasible.append(float(trace[-1].get("gain_ratio", 0.0) or 0.0))

                joint_actions = _selector(policy, env, observations)
                resolved = {
                    aid: env._raw_action_to_shielded_action(joint_actions[aid], observations[aid])
                    for aid in env.agent_ids
                }
                observations, _rewards, dones, _infos = env.step(
                    joint_actions,
                    prebuilt_observations=observations,
                    pre_resolved_actions=resolved,
                )
                if all(dones.values()):
                    break

    threshold = float(min_noma_gain_ratio or 0.0)
    return {
        "min_noma_gain_ratio": threshold,
        "infeasible_due_to_gain_ratio": _quantiles(infeasible_due_to_gain_ratio),
        "overlay_feasible": _quantiles(overlay_feasible),
        "bands": {
            "within_0p01_below": int(sum(threshold - 0.01 <= x < threshold for x in infeasible_due_to_gain_ratio)),
            "within_0p02_below": int(sum(threshold - 0.02 <= x < threshold for x in infeasible_due_to_gain_ratio)),
            "within_0p05_below": int(sum(threshold - 0.05 <= x < threshold for x in infeasible_due_to_gain_ratio)),
            "below_1p00": int(sum(x < 1.00 for x in infeasible_due_to_gain_ratio)),
            "below_0p95": int(sum(x < 0.95 for x in infeasible_due_to_gain_ratio)),
            "below_0p90": int(sum(x < 0.90 for x in infeasible_due_to_gain_ratio)),
        },
    }


def _retention_sweep(policy: str, scenarios: list[tuple[int, int]], seeds: list[int], packet_bits: int, thresholds: list[float]):
    out: dict[str, dict[str, float | int]] = {}
    for threshold in thresholds:
        overlay = 0
        puncture = 0
        keep = 0
        for embb_users, urllc_users in scenarios:
            for seed in seeds:
                env, observations = _build_eval_env(policy, embb_users, urllc_users, packet_bits, seed)
                if policy == "greedy":
                    env.rl_cfg.env.compare_greedy_overlay_retention_threshold = float(threshold)
                elif policy == "pure_superposition":
                    env.rl_cfg.env.compare_pure_superposition_overlay_retention_threshold = float(threshold)
                else:
                    raise ValueError(f"Unsupported policy: {policy}")

                while not bool(getattr(env, "episode_done", False)):
                    planning_phase = all(
                        bool(observations[aid].metadata.get("planning_phase", 0.0)) for aid in env.agent_ids
                    )
                    if planning_phase:
                        observations, _rewards, dones, _infos = _keep_step(env, observations)
                        if all(dones.values()):
                            break
                        continue

                    joint_actions = _selector(policy, env, observations)
                    resolved = {
                        aid: env._raw_action_to_shielded_action(joint_actions[aid], observations[aid])
                        for aid in env.agent_ids
                    }
                    for action in resolved.values():
                        mode = int(action.action.mode)
                        if mode == MODE_OVERLAY:
                            overlay += 1
                        elif mode == MODE_PUNCTURE:
                            puncture += 1
                        else:
                            keep += 1
                    observations, _rewards, dones, _infos = env.step(
                        joint_actions,
                        prebuilt_observations=observations,
                        pre_resolved_actions=resolved,
                    )
                    if all(dones.values()):
                        break

        decisions = overlay + puncture + keep
        out[str(threshold)] = {
            "overlay": int(overlay),
            "puncture": int(puncture),
            "keep": int(keep),
            "decisions": int(decisions),
            "overlay_ratio": float(overlay / decisions) if decisions else 0.0,
            "puncture_ratio": float(puncture / decisions) if decisions else 0.0,
            "keep_ratio": float(keep / decisions) if decisions else 0.0,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit overlay gain-ratio distribution and retention-threshold sensitivity.")
    parser.add_argument("--scenarios", type=str, default="10:30,20:20", help="Comma-separated eMBB:URLLC pairs, e.g. 10:30,20:20")
    parser.add_argument("--seeds", type=str, default="43,59", help="Comma-separated seeds")
    parser.add_argument("--packet-bits", type=int, default=24)
    parser.add_argument("--gain-policies", type=str, default="greedy,pure_superposition")
    parser.add_argument("--retention-policies", type=str, default="greedy,pure_superposition")
    parser.add_argument("--retention-thresholds", type=str, default="0.0,0.85,0.90,0.95")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    scenarios = _parse_scenarios(args.scenarios)
    seeds = _parse_int_list(args.seeds)
    retention_thresholds = _parse_float_list(args.retention_thresholds)
    gain_policies = [part.strip() for part in str(args.gain_policies).split(",") if part.strip()]
    retention_policies = [part.strip() for part in str(args.retention_policies).split(",") if part.strip()]

    payload = {
        "meta": {
            "scenarios": scenarios,
            "seeds": seeds,
            "packet_bits": int(args.packet_bits),
            "retention_thresholds": retention_thresholds,
        },
        "gain_ratio": {},
        "retention_sweep": {},
    }

    for policy in gain_policies:
        payload["gain_ratio"][policy] = _gain_ratio_stats(policy, scenarios, seeds, int(args.packet_bits))
    for policy in retention_policies:
        payload["retention_sweep"][policy] = _retention_sweep(
            policy,
            scenarios,
            seeds,
            int(args.packet_bits),
            retention_thresholds,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
