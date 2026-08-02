from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .run_fixed_user_blocklength_compare import (
    _apply_channel_setting_env,
    _build_policy_config,
    _build_scene_id,
)
from .types import HybridAction, MODE_KEEP, MODE_OVERLAY, MODE_PUNCTURE
from .unified_policy_runner import _clone_cfg, _configure_eval_env, _load_mappo_model


def _restore_env(previous: Dict[str, str | None]) -> None:
    import os

    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)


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


def _mode_name(mode: int) -> str:
    if int(mode) == MODE_OVERLAY:
        return "OVERLAY"
    if int(mode) == MODE_PUNCTURE:
        return "PUNCTURE"
    return "KEEP"


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _candidate_mode_lists(obs) -> Dict[str, object]:
    overlay_options: List[int] = []
    puncture_options: List[int] = []
    overlay_packet_ids: List[int] = []
    puncture_packet_ids: List[int] = []
    overlay_owners: List[int] = []
    puncture_owners: List[int] = []
    for option_idx, candidate in enumerate(obs.candidates, start=1):
        if bool(candidate.overlay_feasible):
            overlay_options.append(int(option_idx))
            overlay_packet_ids.append(int(candidate.packet_id))
            overlay_owners.append(int(candidate.embb_owner_for_mode(MODE_OVERLAY)))
        if bool(candidate.puncture_feasible):
            puncture_options.append(int(option_idx))
            puncture_packet_ids.append(int(candidate.packet_id))
            puncture_owners.append(int(candidate.embb_owner_for_mode(MODE_PUNCTURE)))
    return {
        "candidate_count": int(len(obs.candidates)),
        "mode_mask": np.asarray(obs.masks.mode_mask, dtype=float).round(6).tolist(),
        "overlay_option_indices": overlay_options,
        "puncture_option_indices": puncture_options,
        "overlay_packet_ids": overlay_packet_ids,
        "puncture_packet_ids": puncture_packet_ids,
        "overlay_owner_ids": overlay_owners,
        "puncture_owner_ids": puncture_owners,
    }


def _candidate_detail_list(env, obs) -> List[Dict[str, object]]:
    details: List[Dict[str, object]] = []
    for option_idx, candidate in enumerate(obs.candidates, start=1):
        details.append(
            {
                "option_index": int(option_idx),
                "packet_id": int(getattr(candidate, "packet_id", -1)),
                "source_user": int(getattr(candidate, "source_user", -1)),
                "associated_uav": int(getattr(candidate, "associated_uav", -1)),
                "overlay_feasible": bool(getattr(candidate, "overlay_feasible", False)),
                "puncture_feasible": bool(getattr(candidate, "puncture_feasible", False)),
                "overlay_owner": int(candidate.embb_owner_for_mode(MODE_OVERLAY)),
                "puncture_owner": int(candidate.embb_owner_for_mode(MODE_PUNCTURE)),
                "overlay_loss": float(candidate.loss_for_mode(MODE_OVERLAY)),
                "puncture_loss": float(candidate.loss_for_mode(MODE_PUNCTURE)),
                "overlay_reliability": float(candidate.reliability_for_mode(MODE_OVERLAY)),
                "puncture_reliability": float(candidate.reliability_for_mode(MODE_PUNCTURE)),
                "overlay_required_power": float(candidate.required_power_for_mode(MODE_OVERLAY)),
                "puncture_required_power": float(candidate.required_power_for_mode(MODE_PUNCTURE)),
                "gate_detail": _candidate_gate_detail(env, candidate),
                "overlay_search_trace": _json_safe(list(getattr(candidate, "overlay_search_trace", []) or [])),
            }
        )
    return details


def _req07_overlay_rel_target(env) -> float:
    requested_mix_ratio = float(getattr(env.sim_cfg, "urllc_user_ratio", 0.0) or 0.0)
    actual_load = float(env._current_actual_load())
    try:
        req07_custom_enabled = str(
            os.getenv("SR_MAPPO_OWNER_TOPK_REQ07_ENABLE", "0") or "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
    except Exception:
        req07_custom_enabled = False
    try:
        req07_load_start = float(
            str(os.getenv("SR_MAPPO_OWNER_TOPK_REQ07_LOAD_START", "15") or "15").strip()
        )
    except Exception:
        req07_load_start = 15.0
    try:
        req07_load_end = float(
            str(os.getenv("SR_MAPPO_OWNER_TOPK_REQ07_LOAD_END", "18") or "18").strip()
        )
    except Exception:
        req07_load_end = 18.0
    try:
        req07_overlay_rel_margin = float(
            str(os.getenv("SR_MAPPO_OWNER_TOPK_REQ07_OVERLAY_REL_MARGIN", "0.02") or "0.02").strip()
        )
    except Exception:
        req07_overlay_rel_margin = 0.02
    req07_overlay_rel_margin = float(np.clip(req07_overlay_rel_margin, 0.0, 0.25))
    req07_candidate_relax_active = bool(
        req07_custom_enabled
        and abs(float(requested_mix_ratio) - 0.7) <= 1.0e-6
        and float(actual_load) >= float(req07_load_start)
        and float(actual_load) <= float(req07_load_end)
    )
    return float(
        np.clip(
            (1.0 - float(env.urllc_cfg.target_error_probability))
            - (req07_overlay_rel_margin if req07_candidate_relax_active else 0.0),
            0.0,
            1.0,
        )
    )


def _candidate_gate_detail(env, candidate) -> Dict[str, object]:
    overlay_rel_target = _req07_overlay_rel_target(env)
    min_post_sic = float(10.0 ** (float(env.algo_cfg.embb_min_sic_snir_db) / 10.0))
    min_overlay_retention = float(getattr(env.rl_cfg.env, "min_overlay_retention", 0.0) or 0.0)

    overlay_reliability = float(getattr(candidate, "overlay_reliability", 0.0) or 0.0)
    post_sic_snir = float(getattr(candidate, "post_sic_snir", 0.0) or 0.0)
    overlay_retention = float(getattr(candidate, "overlay_retention", 0.0) or 0.0)
    overlay_loss = float(getattr(candidate, "overlay_loss", 0.0) or 0.0)
    puncture_loss = float(getattr(candidate, "puncture_loss", 0.0) or 0.0)
    overlay_utility = float(getattr(candidate, "overlay_utility", 0.0) or 0.0)
    puncture_utility = float(getattr(candidate, "puncture_utility", 0.0) or 0.0)

    one_minus_ret = max(1.0 - overlay_retention, 1.0e-12)
    base_rate_local = float(overlay_loss / one_minus_ret) if overlay_retention < 0.999999 else float(puncture_loss)
    overlay_retained_rate = float(base_rate_local * overlay_retention)
    puncture_retained_rate = float(max(base_rate_local - puncture_loss, 0.0))
    overlay_margin = float(overlay_retained_rate - puncture_retained_rate)

    reliability_margin = float(overlay_reliability - overlay_rel_target)
    post_sic_margin = float(post_sic_snir - min_post_sic)
    retention_margin = float(overlay_retention - min_overlay_retention)

    allow_negative_overlay_margin = bool(getattr(env.rl_cfg.env, "allow_negative_overlay_margin", False))
    enforce_positive_overlay = bool(getattr(env.rl_cfg.env, "enforce_throughput_positive_overlay", False))

    failed_flags = {
        "reliability": bool(getattr(candidate, "cause_overlay_reliability_failed", False)),
        "sic": bool(getattr(candidate, "cause_overlay_sic_failed", False)),
        "retention": bool(getattr(candidate, "cause_overlay_retention_gate_blocked", False)),
        "negative_margin": bool(getattr(candidate, "cause_overlay_margin_blocked", False)),
        "positive_gate": bool(getattr(candidate, "cause_overlay_positive_gate_blocked", False)),
        "gain_ratio": bool(getattr(candidate, "cause_gain_ratio_unqualified", False)),
        "required_power": bool(getattr(candidate, "cause_required_power_exceeds_budget", False)),
        "cross_uav_interference": bool(getattr(candidate, "cause_cross_uav_interference_too_high", False)),
        "no_overlay_owner": bool(getattr(candidate, "cause_no_overlay_owner_available", False)),
        "other": bool(getattr(candidate, "cause_other_structural_reason", False)),
    }
    first_failed_gate = None
    for gate_name in (
        "no_overlay_owner",
        "gain_ratio",
        "required_power",
        "reliability",
        "sic",
        "retention",
        "negative_margin",
        "positive_gate",
        "cross_uav_interference",
        "other",
    ):
        if failed_flags.get(gate_name, False):
            first_failed_gate = gate_name
            break

    return {
        "overlay_rel_target": float(overlay_rel_target),
        "overlay_reliability": float(overlay_reliability),
        "overlay_reliability_margin": float(reliability_margin),
        "min_post_sic": float(min_post_sic),
        "post_sic_snir": float(post_sic_snir),
        "post_sic_margin": float(post_sic_margin),
        "min_overlay_retention": float(min_overlay_retention),
        "overlay_retention": float(overlay_retention),
        "overlay_retention_margin": float(retention_margin),
        "overlay_retained_rate": float(overlay_retained_rate),
        "puncture_retained_rate": float(puncture_retained_rate),
        "overlay_margin": float(overlay_margin),
        "allow_negative_overlay_margin": bool(allow_negative_overlay_margin),
        "enforce_throughput_positive_overlay": bool(enforce_positive_overlay),
        "overlay_utility": float(overlay_utility),
        "puncture_utility": float(puncture_utility),
        "overlay_utility_margin": float(overlay_utility - puncture_utility),
        "final_overlay_feasible": bool(getattr(candidate, "overlay_feasible", False)),
        "failed_flags": failed_flags,
        "first_failed_gate": first_failed_gate,
    }


def _candidate_payload(candidate, mode: int) -> Optional[Dict[str, object]]:
    if candidate is None:
        return None
    return {
        "packet_id": int(getattr(candidate, "packet_id", -1)),
        "source_user": int(getattr(candidate, "source_user", -1)),
        "associated_uav": int(getattr(candidate, "associated_uav", -1)),
        "mode": _mode_name(mode),
        "embb_owner": int(candidate.embb_owner_for_mode(int(mode))),
        "loss": float(candidate.loss_for_mode(int(mode))),
        "reliability": float(candidate.reliability_for_mode(int(mode))),
        "required_power": float(candidate.required_power_for_mode(int(mode))),
        "channel_gain": float(getattr(candidate, "channel_gain", 0.0) or 0.0),
    }


def _effective_embb_rate_mbps(env) -> float:
    rates, _power, _ov, _pu = env._compute_episode_embb_metrics(
        ignore_intercell=False,
        apply_local_puncture_deduction=True,
        apply_embb_source_mask=True,
    )
    return float(np.sum(np.asarray(rates, dtype=float))) / 1.0e6


def _phase0_power_matrix(env) -> List[List[float]]:
    mat = getattr(env, "embb_power_scale_per_uav_rb", None)
    if mat is None:
        return []
    return np.asarray(mat, dtype=float).round(9).tolist()


def _owner_map(env) -> List[List[int]]:
    owner = env._effective_owner_map(getattr(env, "owner_per_uav_rb", None))
    if owner is None:
        return []
    return np.asarray(owner, dtype=int).tolist()


def _policy_output(env, model, observations, actor_hidden, critic_hidden, deterministic: bool = True):
    device = model.power_log_std.device
    local_obs = torch.from_numpy(
        np.stack([observations[agent_id].local_obs for agent_id in env.agent_ids]).astype(np.float32)
    ).to(device)
    global_obs = torch.from_numpy(
        np.stack([observations[agent_id].global_obs for agent_id in env.agent_ids]).astype(np.float32)
    ).to(device)
    mode_mask = torch.from_numpy(
        np.stack([observations[agent_id].masks.mode_mask for agent_id in env.agent_ids]).astype(np.float32)
    ).to(device)
    packet_mask = torch.from_numpy(
        np.stack([observations[agent_id].masks.packet_mask for agent_id in env.agent_ids]).astype(np.float32)
    ).to(device)
    embb_owner_mask = torch.from_numpy(
        np.stack([observations[agent_id].masks.embb_owner_mask for agent_id in env.agent_ids]).astype(np.float32)
    ).to(device)
    output = model.act(
        local_obs=local_obs,
        global_obs=global_obs,
        mode_mask=mode_mask,
        packet_mask=packet_mask,
        embb_owner_mask=embb_owner_mask,
        actor_hidden=actor_hidden,
        critic_hidden=critic_hidden,
        deterministic=bool(deterministic),
    )
    joint_actions = {}
    for idx, agent_id in enumerate(env.agent_ids):
        joint_actions[agent_id] = HybridAction(
            mode=int(output.mode[idx].item()),
            packet_option=int(output.packet_option[idx].item()),
            power_delta=0.0,
            embb_owner_option=int(output.embb_owner_option[idx].item()),
            embb_power_delta=float(output.embb_power_delta[idx].item()),
        )
    planning_phase = all(
        bool(observations[agent_id].metadata.get("planning_phase", 0.0))
        for agent_id in env.agent_ids
    )
    if (not planning_phase) and (not bool(getattr(env.rl_cfg.env, "allow_phase_a_embb_power_adjustment", False))):
        for agent_id in env.agent_ids:
            joint_actions[agent_id].embb_power_delta = 0.0
    return output, joint_actions, output.actor_hidden.detach(), output.critic_hidden.detach()


def _masked_probs_from_logits(logits: np.ndarray) -> np.ndarray:
    stable = np.asarray(logits, dtype=np.float64)
    max_val = np.max(stable)
    exp = np.exp(stable - max_val)
    denom = np.sum(exp)
    if denom <= 0.0 or not np.isfinite(denom):
        return np.zeros_like(stable)
    return exp / denom


def _option_to_packet_id(obs, option_idx: int) -> Optional[int]:
    if int(option_idx) <= 0 or int(option_idx) > len(obs.candidates):
        return None
    return int(getattr(obs.candidates[int(option_idx) - 1], "packet_id", -1))


def _topk_packet_debug(obs, packet_logits_row: np.ndarray, k: int = 3) -> List[Dict[str, object]]:
    probs = _masked_probs_from_logits(packet_logits_row)
    order = list(np.argsort(-probs))
    top_items: List[Dict[str, object]] = []
    for option_idx in order[: int(k)]:
        packet_id = _option_to_packet_id(obs, int(option_idx))
        top_items.append(
            {
                "option_index": int(option_idx),
                "packet_id": packet_id,
                "logit": float(packet_logits_row[int(option_idx)]),
                "prob": float(probs[int(option_idx)]),
            }
        )
    return top_items


def _mode_debug(mode_logits_row: np.ndarray) -> Dict[str, object]:
    probs = _masked_probs_from_logits(mode_logits_row)
    return {
        "logits": [float(x) for x in mode_logits_row.tolist()],
        "probs": [float(x) for x in probs.tolist()],
        "top_mode": int(np.argmax(probs)),
    }


def _packet_debug(obs, packet_logits_row: np.ndarray, selected_option: int) -> Dict[str, object]:
    probs = _masked_probs_from_logits(packet_logits_row)
    return {
        "logits": [float(x) for x in packet_logits_row.tolist()],
        "probs": [float(x) for x in probs.tolist()],
        "selected_option": int(selected_option),
        "selected_packet_id": _option_to_packet_id(obs, int(selected_option)),
        "top3": _topk_packet_debug(obs, packet_logits_row, k=3),
    }


def _run_trace(env, model, *, seed: int, target_scale: float) -> Dict[str, object]:
    observations, _info = env.reset(seed=int(seed))
    actor_hidden, critic_hidden = model.initial_state(batch_size=len(env.agent_ids), device=model.power_log_std.device)
    done = False
    step_index = 0
    trace: List[Dict[str, object]] = []
    scale_action = _target_scale_to_action_value(env, float(target_scale))

    while not done:
        planning_phase = all(
            bool(observations[agent_id].metadata.get("planning_phase", 0.0))
            for agent_id in env.agent_ids
        )
        minislot, rb = env._current_cell()
        pre_owner_map = _owner_map(env)
        pre_power_matrix = _phase0_power_matrix(env)
        output, raw_actions, actor_hidden, critic_hidden = _policy_output(
            env,
            model,
            observations,
            actor_hidden,
            critic_hidden,
            deterministic=True,
        )
        if planning_phase:
            for agent_id in env.agent_ids:
                raw_actions[agent_id].embb_power_delta = float(scale_action)

        if planning_phase:
            resolved = {
                agent_id: env._raw_action_to_shielded_action(raw_actions[agent_id], observations[agent_id])
                for agent_id in env.agent_ids
            }
        else:
            resolved = env._resolve_executed_actions(
                raw_actions,
                observations,
                minislot=minislot,
                rb=rb,
            )

        step_agents: List[Dict[str, object]] = []
        for local_idx, agent_id in enumerate(env.agent_ids):
            obs = observations[agent_id]
            raw = raw_actions[agent_id]
            final = resolved[agent_id].action
            info = dict(getattr(resolved[agent_id], "phase_a_embb_power_info", {}) or {})
            mode_logits_row = output.mode_logits[local_idx].detach().cpu().numpy()
            packet_logits_row = output.packet_logits[local_idx].detach().cpu().numpy()
            step_agents.append(
                {
                    "agent_id": str(agent_id),
                    "uav_idx": int(local_idx),
                    "candidate_summary": _candidate_mode_lists(obs),
                    "candidate_details": _candidate_detail_list(env, obs),
                    "policy_debug": {
                        "mode": _mode_debug(mode_logits_row),
                        "packet": _packet_debug(obs, packet_logits_row, int(raw.packet_option)),
                    },
                    "raw_action": {
                        "mode": _mode_name(raw.mode),
                        "mode_int": int(raw.mode),
                        "packet_option": int(raw.packet_option),
                        "embb_owner_option": int(raw.embb_owner_option),
                        "embb_power_delta": float(raw.embb_power_delta),
                    },
                    "executed_action": {
                        "mode": _mode_name(final.mode),
                        "mode_int": int(final.mode),
                        "packet_option": int(final.packet_option),
                        "embb_owner_option": int(final.embb_owner_option),
                        "embb_power_delta": float(final.embb_power_delta),
                    },
                    "executed_candidate": _candidate_payload(resolved[agent_id].candidate, int(final.mode)),
                    "phase_a_embb_power_info": _json_safe(info),
                }
            )

        observations, _rewards, dones, infos = env.step(raw_actions)
        done = all(dones.values())
        ref_info = infos[env.agent_ids[0]]
        reward_terms = dict(ref_info.get("reward_terms", {}) or {})
        post_owner_map = _owner_map(env)
        post_power_matrix = _phase0_power_matrix(env)
        step_trace = {
            "step_index": int(step_index),
            "planning_phase": bool(planning_phase),
            "minislot": int(minislot),
            "rb": int(rb),
            "target_scale": float(target_scale),
            "scale_action_override": float(scale_action if planning_phase else 0.0),
            "pre_owner_map": pre_owner_map,
            "post_owner_map": post_owner_map,
            "pre_phase0_power_scale_per_uav_rb": pre_power_matrix,
            "post_phase0_power_scale_per_uav_rb": post_power_matrix,
            "post_embb_sum_rate_mbps": float(_effective_embb_rate_mbps(env)),
            "team_reward_step": float(ref_info.get("team_reward", 0.0) or 0.0),
            "scheduled_packets_total": float(ref_info.get("scheduled_packets_total", 0.0) or 0.0),
            "remaining_packets": float(ref_info.get("remaining_packets", 0.0) or 0.0),
            "reward_terms": _json_safe(reward_terms),
            "agents": step_agents,
        }
        trace.append(step_trace)
        step_index += 1

    summary = dict(env.summarize_episode())
    return {
        "target_scale": float(target_scale),
        "phase0_assignment_trace": _json_safe(list(getattr(env, "phase0_assignment_trace", []) or [])),
        "trace": trace,
        "summary": _json_safe(summary),
    }


def _agent_signature(agent: Dict[str, object]) -> Tuple:
    raw_action = dict(agent.get("raw_action", {}) or {})
    exe_action = dict(agent.get("executed_action", {}) or {})
    cand = agent.get("executed_candidate")
    cand_packet = -1 if cand is None else int(cand.get("packet_id", -1))
    return (
        int(raw_action.get("mode_int", -1)),
        int(raw_action.get("packet_option", -1)),
        int(raw_action.get("embb_owner_option", -1)),
        round(float(raw_action.get("embb_power_delta", 0.0) or 0.0), 9),
        int(exe_action.get("mode_int", -1)),
        int(exe_action.get("packet_option", -1)),
        int(exe_action.get("embb_owner_option", -1)),
        round(float(exe_action.get("embb_power_delta", 0.0) or 0.0), 9),
        int(cand_packet),
    )


def _compare_steps(a: Dict[str, object], b: Dict[str, object]) -> Optional[Dict[str, object]]:
    reasons: List[str] = []
    if bool(a.get("planning_phase")) != bool(b.get("planning_phase")):
        reasons.append("planning_phase")
    if int(a.get("minislot", -1)) != int(b.get("minislot", -1)) or int(a.get("rb", -1)) != int(b.get("rb", -1)):
        reasons.append("cell_index")
    if a.get("post_owner_map") != b.get("post_owner_map"):
        reasons.append("owner_map")
    if a.get("post_phase0_power_scale_per_uav_rb") != b.get("post_phase0_power_scale_per_uav_rb"):
        reasons.append("phase0_power_scale_matrix")
    if abs(float(a.get("post_embb_sum_rate_mbps", 0.0)) - float(b.get("post_embb_sum_rate_mbps", 0.0))) > 1e-9:
        reasons.append("embb_sum_rate")
    agents_a = list(a.get("agents", []) or [])
    agents_b = list(b.get("agents", []) or [])
    if len(agents_a) != len(agents_b):
        reasons.append("agent_count")
    else:
        for idx, (aa, bb) in enumerate(zip(agents_a, agents_b)):
            if _agent_signature(aa) != _agent_signature(bb):
                reasons.append(f"agent_{idx}_action")
    if not reasons:
        return None
    return {
        "step_index": int(a.get("step_index", -1)),
        "planning_phase": bool(a.get("planning_phase")),
        "minislot": int(a.get("minislot", -1)),
        "rb": int(a.get("rb", -1)),
        "reasons": reasons,
        "scale_a_embb_sum_rate_mbps": float(a.get("post_embb_sum_rate_mbps", 0.0)),
        "scale_b_embb_sum_rate_mbps": float(b.get("post_embb_sum_rate_mbps", 0.0)),
        "scale_a_team_reward_step": float(a.get("team_reward_step", 0.0)),
        "scale_b_team_reward_step": float(b.get("team_reward_step", 0.0)),
        "scale_a_owner_map": a.get("post_owner_map"),
        "scale_b_owner_map": b.get("post_owner_map"),
        "scale_a_agents": agents_a,
        "scale_b_agents": agents_b,
    }


def _summarize_divergence(trace_a: Dict[str, object], trace_b: Dict[str, object]) -> Dict[str, object]:
    steps_a = list(trace_a.get("trace", []) or [])
    steps_b = list(trace_b.get("trace", []) or [])
    first_divergence = None
    divergence_count = 0
    for step_a, step_b in zip(steps_a, steps_b):
        diff = _compare_steps(step_a, step_b)
        if diff is not None:
            divergence_count += 1
            if first_divergence is None:
                first_divergence = diff
    summary_a = dict(trace_a.get("summary", {}) or {})
    summary_b = dict(trace_b.get("summary", {}) or {})
    return {
        "trace_length_a": int(len(steps_a)),
        "trace_length_b": int(len(steps_b)),
        "divergent_step_count": int(divergence_count),
        "first_divergence": first_divergence,
        "episode_summary_delta": {
            "embb_total_rate_after_puncture_deduction_mbps": (
                float(summary_a.get("embb_total_rate_after_puncture_deduction", 0.0) or 0.0)
                - float(summary_b.get("embb_total_rate_after_puncture_deduction", 0.0) or 0.0)
            )
            / 1.0e6,
            "admission": float(summary_a.get("admission", 0.0) or 0.0)
            - float(summary_b.get("admission", 0.0) or 0.0),
            "total_power": float(summary_a.get("total_power", 0.0) or 0.0)
            - float(summary_b.get("total_power", 0.0) or 0.0),
        },
    }


def run_compare(
    *,
    checkpoint_path: str,
    embb_users: int,
    urllc_users: int,
    packet_bits: int,
    seed: int,
    scale_a: float,
    scale_b: float,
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
        env_a, model_a = _load_mappo_model(cfg, checkpoint_path, component_overrides=component_overrides)
        _configure_eval_env(env_a, total_load=None, mix_ratio=None, explicit_mix_weights=None)
        trace_a = _run_trace(env_a, model_a, seed=int(seed), target_scale=float(scale_a))

        env_b, model_b = _load_mappo_model(cfg, checkpoint_path, component_overrides=component_overrides)
        _configure_eval_env(env_b, total_load=None, mix_ratio=None, explicit_mix_weights=None)
        trace_b = _run_trace(env_b, model_b, seed=int(seed), target_scale=float(scale_b))

        return {
            "audit_type": "phase0_power_trace_compare",
            "checkpoint_path": str(Path(checkpoint_path).resolve()),
            "scene_id": str(scene_id),
            "embb_users": int(embb_users),
            "urllc_users": int(urllc_users),
            "packet_bits": int(packet_bits),
            "seed": int(seed),
            "scale_a": float(scale_a),
            "scale_b": float(scale_b),
            "trace_a": trace_a,
            "trace_b": trace_b,
            "divergence_summary": _summarize_divergence(trace_a, trace_b),
        }
    finally:
        _restore_env(env_backup)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two Phase-0 power scales with full rollout traces.")
    parser.add_argument("--checkpoint", required=True, help="Path to MAPPO checkpoint.")
    parser.add_argument("--embb-users", type=int, required=True)
    parser.add_argument("--urllc-users", type=int, required=True)
    parser.add_argument("--packet-bits", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scale-a", type=float, required=True)
    parser.add_argument("--scale-b", type=float, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    payload = run_compare(
        checkpoint_path=str(args.checkpoint),
        embb_users=int(args.embb_users),
        urllc_users=int(args.urllc_users),
        packet_bits=int(args.packet_bits),
        seed=int(args.seed),
        scale_a=float(args.scale_a),
        scale_b=float(args.scale_b),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    print(f"[PHASE0-POWER-TRACE-COMPARE] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
