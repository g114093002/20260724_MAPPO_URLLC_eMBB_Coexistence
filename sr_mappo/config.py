"""Configuration objects for Shielded Recurrent Action-Masked MAPPO."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import torch


@dataclass
class HybridActionConfig:
    """Hybrid action space specification."""

    max_candidate_packets: int = 8
    max_embb_candidates: int = 12
    # Phase-0 owner action space:
    # - "candidate_option_with_null": legacy {0(null), 1..M(candidates)}
    # - "global_owner_id_no_null": owner id directly in [0..global_embb_owner_dim-1], masked to valid eMBB owners
    embb_owner_action_space: str = "candidate_option_with_null"
    # Only used when embb_owner_action_space == "global_owner_id_no_null".
    # Must be >= the maximum eMBB UE count the run can reach across curriculum/eval loads.
    global_embb_owner_dim: int = 32
    num_mode_actions: int = 3
    continuous_power: bool = True
    power_delta_limit: float = 0.45
    power_delta_pos_scale: float = 1.0
    power_delta_neg_scale: float = 1.0
    embb_power_delta_limit: float = 0.45
    # Phase-A eMBB power uses a small residual multiplicative update:
    # executed_scale = base_scale * (1 + alpha * tanh(raw_delta)), alpha in (0, 1).
    # Keep this small to avoid immediate cap/floor saturation and to preserve sign sensitivity.
    phase_a_embb_power_residual_alpha: float = 0.05
    bootstrap_with_discrete_power: bool = False
    initial_power_bins: int = 8
    include_null_packet_option: bool = True
    include_null_embb_option: bool = True
    min_overlay_candidate_slots: int = 1
    overlay_candidate_share: float = 0.375


@dataclass
class RewardConfig:
    """Minimal step-first reward coefficients for SR-MAPPO."""

    schedule_success_weight: float = 0.25
    embb_damage_weight: float = 0.16
    puncture_extra_penalty: float = 0.05
    overlay_gain_weight: float = 0.08
    overlay_margin_weight: float = 0.15
    missed_overlay_penalty: float = 0.12
    safe_puncture_preference_penalty_weight: float = 0.0
    overlay_margin_needed_to_override_puncture: float = 0.0
    puncture_loss_safe_threshold: float = 0.0
    safe_puncture_bonus_weight: float = 0.0
    overlay_good_candidate_bonus_weight: float = 0.0
    puncture_when_good_overlay_available_penalty_weight: float = 0.0
    overlay_when_safe_puncture_penalty_weight: float = 0.0
    # v5 alias: prefer explicit naming for intercell-aware overlay penalty when safer puncture exists.
    overlay_when_lower_intercell_puncture_available_penalty_weight: float = 0.0
    missed_feasible_puncture_penalty_weight: float = 0.0
    power_penalty_scale: float = 0.01
    power_penalty_soft_budget: float = 0.0
    power_penalty_use_squared_hinge: bool = False
    overlay_power_surcharge_weight: float = 0.0
    conditional_overlay_regret_penalty_weight: float = 0.0
    conditional_mode_regret_penalty_weight: float = 0.0
    w_soft_paired_mode_regret: float = 0.0
    soft_paired_mode_regret_embb_loss_margin: float = 0.01
    soft_paired_mode_regret_beta_power: float = 2.0
    soft_paired_mode_regret_beta_reliability: float = 2.0
    soft_paired_mode_regret_eps: float = 1.0e-8
    # Step-level intercell-aware penalty: penalize outgoing intercell interference deltas versus eMBB-only baseline.
    # Normalized by `terminal_intercell_penalty_normalizer`.
    step_intercell_outgoing_delta_penalty_weight: float = 0.0
    # Step-level action intercell penalty: penalize selected-action victim-side intercell cost
    # (selected_action_intercell_cost_after_source_mask). Normalized by `step_action_intercell_penalty_normalizer`.
    step_action_intercell_penalty_weight: float = 0.0
    step_action_intercell_penalty_normalizer: float = 1.0e-10
    # Interference-aware admission shaping (step-level; off by default).
    low_interference_admission_bonus_weight: float = 0.0
    # If <=0, env uses a running normalization/budget (recommended).
    low_interference_admission_intercell_scale: float = 0.0
    high_intercell_admission_penalty_weight: float = 0.0
    # Running baseline for the intercell budget (within episode).
    high_intercell_admission_budget_ema_beta: float = 0.95
    keep_feasible_penalty: float = 0.10
    invalid_action_penalty: float = 0.06
    collision_rewrite_penalty: float = 0.20
    power_projection_penalty: float = 0.05
    urgency_reward_weight: float = 0.15
    keep_urgent_penalty_weight: float = 0.25
    admission_quota_pressure_weight: float = 0.15
    terminal_unscheduled_penalty: float = 8.00
    terminal_embb_rate_weight: float = 1.50
    terminal_urllc_admission_weight: float = 4.00
    terminal_urllc_admission_target: float = 0.78
    terminal_urllc_admission_log_alpha: float = 0.0
    terminal_urllc_admission_penalty: float = 12.00
    terminal_urllc_admission_use_target_aware_linear: bool = False
    terminal_urllc_admission_tail_weight_ratio: float = 1.0
    terminal_urllc_reliability_floor: float = 0.0
    terminal_embb_surplus_bonus_weight: float = 0.0
    terminal_embb_rate_guardrail_penalty_weight: float = 0.0
    terminal_embb_rate_target_ratio: float = 0.0
    terminal_embb_rate_guardrail_eps: float = 1.0e-8
    step_embb_deficit_weight: float = 0.0
    step_embb_deficit_target_ratio: float = 0.0
    step_embb_deficit_eps: float = 1.0e-8
    step_embb_deficit_use_squared_hinge: bool = True
    terminal_urllc_reliability_shortfall_penalty_weight: float = 0.0
    terminal_urllc_reliability_hard_violation_penalty: float = 0.0
    terminal_embb_fairness_weight: float = 0.00
    terminal_embb_min_rate_penalty: float = 3.00
    terminal_embb_rate_normalizer: float = 5.0e6
    terminal_throughput_per_watt_weight: float = 0.0
    terminal_throughput_per_watt_normalizer: float = 1.0e6
    terminal_served_user_rate_weight: float = 0.0
    terminal_served_user_rate_normalizer: float = 1.0e6
    terminal_thin_service_penalty_weight: float = 0.0
    terminal_thin_service_threshold_bps: float = 0.0
    terminal_puncture_loss_penalty_weight: float = 0.0
    terminal_power_ratio_penalty_weight: float = 0.0
    terminal_overlay_retention_bonus: float = 0.0
    terminal_scheduled_packets_reward_weight: float = 0.0
    terminal_zero_admission_active_penalty: float = 0.0
    terminal_no_coexistence_with_feasible_penalty: float = 0.0
    selected_puncture_loss_penalty_weight: float = 0.0
    # Soft admission-guard penalties (hinge above soft threshold, below hard mask).
    step_admission_guard_soft_loss_penalty_weight: float = 0.0
    step_admission_guard_soft_intercell_penalty_weight: float = 0.0
    urllc_tx_power_penalty_scale: float = 0.0
    puncture_mode_usage_penalty: float = 0.0
    overlay_retention_gate_bonus_weight: float = 0.0
    overlay_retention_gate_bonus_threshold: float = 0.0
    early_puncture_collapse_penalty_weight: float = 0.0
    early_puncture_collapse_overlay_ratio_floor: float = 0.0
    early_puncture_collapse_puncture_ratio_ceiling: float = 1.0
    early_puncture_collapse_end_frac: float = 0.0
    load_adaptive_mode_target_weight: float = 0.0
    load_adaptive_puncture_floor_by_load: Dict[float, float] = field(default_factory=dict)
    load_adaptive_overlay_ceiling_by_load: Dict[float, float] = field(default_factory=dict)
    load_adaptive_start_load: float = 15.0
    puncture_admission_bonus_weight: float = 0.0
    safe_admission_bonus_weight: float = 0.0
    unsafe_admission_penalty_weight: float = 0.0
    puncture_safe_bonus_extra_weight: float = 0.0
    safe_embb_retention_threshold: float = 0.0
    unsafe_embb_retention_threshold: float = 0.0
    negative_gap_admission_penalty_weight: float = 0.0
    use_local_embb_opportunity_cost_term: bool = False
    local_embb_opportunity_cost_weight: float = 0.0
    local_embb_opportunity_cost_gate_by_quota: bool = True
    admission_band_bonus_weight: float = 0.0
    admission_band_penalty_weight: float = 0.0
    target_admission_mid_by_load: Dict[float, float] = field(default_factory=dict)
    target_admission_tol_by_load: Dict[float, float] = field(default_factory=dict)
    frontier_mode_bonus_weight: float = 0.0
    frontier_mode_penalty_weight: float = 0.0
    terminal_admission_collapse_penalty_weight: float = 0.0
    terminal_admission_collapse_floor_by_load: Dict[float, float] = field(default_factory=dict)
    planning_embb_rate_weight: float = 1.50
    planning_phase0_total_power_penalty_weight: float = 0.0
    planning_phase0_positive_power_delta_penalty_weight: float = 0.0
    planning_embb_service_weight: float = 0.0
    planning_embb_min_rate_weight: float = 0.0
    planning_embb_fairness_weight: float = 0.0
    planning_cell_edge_weight: float = 0.0
    planning_phase0_intercell_penalty_weight: float = 0.0
    planning_phase0_intercell_over_noise_normalizer: float = 1.0e4
    planning_phase0_blocked_user_penalty_weight: float = 0.0
    planning_phase0_partial_minrate_penalty_weight: float = 0.0
    planning_phase0_near_zero_user_penalty_weight: float = 0.0
    planning_phase0_near_zero_rate_ratio: float = 0.35
    planning_phase0_safe_margin_ratio: float = 1.50
    planning_phase0_safe_user_power_penalty_weight: float = 0.0
    planning_phase0_safe_user_intercell_penalty_weight: float = 0.0
    planning_phase0_selective_intercell_over_noise_normalizer: float = 1.0e4
    use_greedy_terminal_reference: bool = False
    greedy_terminal_reference_mode: str = "original"

    # Separation-oriented reward terms (all off by default; enable via experiment preset).
    embb_positive_rate_bonus_weight: float = 0.0
    embb_service_ratio_bonus_weight: float = 0.0
    power_overuse_penalty_weight: float = 0.0
    owner_change_utilization_bonus_weight: float = 0.0
    owner_effective_change_bonus_weight: float = 0.0
    owner_restored_to_snapshot_penalty_weight: float = 0.0

    # Owner forced-change shaping (off by default; enable via experiment preset).
    owner_change_bonus_weight: float = 0.0
    owner_change_target_ratio: float = 0.20
    owner_change_underuse_penalty_weight: float = 0.0
    owner_same_as_snapshot_penalty_weight: float = 0.0

    # Service/throughput recovery terminal bonuses (off by default; enable via experiment preset).
    terminal_embb_service_ratio_bonus_weight: float = 0.0
    terminal_avg_served_embb_rate_bonus_weight: float = 0.0
    terminal_avg_served_embb_rate_bonus_normalizer: float = 1.0e6
    terminal_embb_min_rate_satisfaction_bonus_weight: float = 0.0

    # Soft admission floor penalty to preserve URLLC admission when optimizing service/throughput.
    terminal_admission_floor_soft_penalty_weight: float = 0.0
    terminal_admission_floor_soft_penalty_floor: float = 0.65
    # Load-aware admission floors/weights (optional; overrides scalar floor/weight when provided).
    terminal_admission_floor_soft_penalty_floor_by_load: Dict[float, float] = field(default_factory=dict)
    terminal_admission_floor_soft_penalty_weight_by_load: Dict[float, float] = field(default_factory=dict)

    # Phase-A power saturation/diversity penalties (off by default; enable via experiment preset).
    terminal_power_saturation_penalty_weight: float = 0.0
    terminal_phase_a_cap_hit_penalty_weight: float = 0.0
    terminal_phase_a_low_diversity_penalty_weight: float = 0.0
    terminal_phase_a_diversity_floor: float = 0.02
    # Optional hinge floors for terminal Phase-A penalties (0.0 => penalize from 0).
    terminal_phase_a_raw_saturation_penalty_floor: float = 0.0
    terminal_phase_a_cap_hit_penalty_floor: float = 0.0

    # Service-preserving terminal gates/bonuses (off by default; enable via experiment preset).
    terminal_embb_service_floor: float = 0.0
    terminal_embb_service_floor_penalty_weight: float = 0.0
    terminal_embb_min_rate_floor: float = 0.0
    terminal_embb_min_rate_floor_penalty_weight: float = 0.0
    terminal_embb_service_bonus_weight: float = 0.0
    terminal_embb_min_rate_bonus_weight: float = 0.0
    urllc_admission_over_service_tradeoff_penalty_weight: float = 0.0
    urllc_admission_over_service_service_floor: float = 0.0

    # Load-aware service floors (optional; used by service recovery presets).
    # Keys are representative average UE loads per UAV (e.g., 5, 10, 15, 20, 25).
    terminal_embb_service_floor_by_load: Dict[float, float] = field(default_factory=dict)
    terminal_embb_min_rate_floor_by_load: Dict[float, float] = field(default_factory=dict)

    # Served-user-count bonus (terminal; optional).
    terminal_embb_served_user_count_weight: float = 0.0
    terminal_embb_served_user_count_normalizer_by_load: Dict[float, float] = field(default_factory=dict)
    # Served-user deficit penalty (terminal; optional; uses the same load-aware targets).
    terminal_embb_served_user_deficit_penalty_weight: float = 0.0

    # Relative-to-greedy service gains (terminal; optional; uses per-episode greedy reference metrics).
    terminal_embb_service_gain_vs_greedy_weight: float = 0.0
    terminal_embb_minrate_gain_vs_greedy_weight: float = 0.0
    terminal_embb_service_vs_greedy_shortfall_penalty_weight: float = 0.0

    # Inter-cell aware terminal penalties (optional; diagnostics keys exist in env summary).
    terminal_intercell_penalty_weight: float = 0.0
    terminal_puncture_intercell_penalty_weight: float = 0.0
    terminal_overlay_intercell_penalty_weight: float = 0.0
    terminal_intercell_penalty_normalizer: float = 1.0e-7
    terminal_intercell_rate_loss_ratio_penalty_weight: float = 0.0
    # Aliases (newer naming) for clarity in experiments (wired in env).
    terminal_intercell_loss_ratio_penalty_weight: float = 0.0
    terminal_mean_intercell_mw_penalty_weight: float = 0.0
    # Extra power/interference penalties relative to the per-episode greedy reference (optional).
    terminal_intercell_power_penalty_weight: float = 0.0
    terminal_total_power_budget_penalty_weight: float = 0.0
    terminal_total_power_over_greedy_penalty_weight: float = 0.0
    terminal_embb_power_over_greedy_penalty_weight: float = 0.0
    terminal_urllc_power_over_greedy_penalty_weight: float = 0.0
    terminal_urllc_power_share_penalty_weight: float = 0.0
    terminal_urllc_power_share_ceiling: float = 1.0
    terminal_power_over_greedy_allowed_ratio: float = 1.10

    # Owner effectiveness shaping (terminal; defaults off; enable via experiment preset).
    owner_effective_service_gain_bonus_weight: float = 0.0
    owner_negative_rate_gain_penalty_weight: float = 0.0
    owner_changed_but_no_service_penalty_weight: float = 0.0
    owner_same_as_snapshot_small_penalty_weight: float = 0.0
    # Owner change quality gate (terminal; prefer these in newer presets).
    owner_negative_service_gain_penalty_weight: float = 0.0
    owner_positive_service_gain_bonus_weight: float = 0.0
    owner_positive_rate_gain_bonus_weight: float = 0.0
    owner_positive_objective_gain_bonus_weight: float = 0.0
    owner_negative_objective_gain_penalty_weight: float = 0.0
    owner_harmful_change_penalty_weight: float = 0.0
    owner_dropped_raw_churn_penalty_weight: float = 0.0

    # Phase-A power regularization (terminal; defaults off; enable via experiment preset).
    phase_a_power_raw_saturation_penalty_weight: float = 0.0
    phase_a_power_cap_hit_penalty_weight: float = 0.0
    phase_a_power_smooth_delta_penalty_weight: float = 0.0
    phase_a_power_diversity_bonus_weight: float = 0.0
    phase_a_power_target_write_ratio: float = 0.0
    phase_a_power_write_ratio_penalty_weight: float = 0.0
    phase_a_power_delta_l2_penalty_weight: float = 0.0
    phase_a_power_cellwise_flattening_penalty_weight: float = 0.0
    phase_a_interference_reduction_bonus_weight: float = 0.5
    phase_a_power_change_penalty_weight: float = 0.05
    phase_a_power_reduction_l2_penalty_weight: float = 0.0
    phase_a_power_saturation_penalty_weight: float = 0.0
    phase_a_power_saturation_threshold: float = 0.9
    embb_service_floor_hinge_penalty_weight: float = 0.0
    embb_service_floor_target: float = 0.55
    terminal_phase_a_effective_nonzero_floor_penalty_weight: float = 0.0
    terminal_phase_a_effective_nonzero_floor: float = 0.15
    terminal_phase_a_abs_delta_floor_penalty_weight: float = 0.0
    terminal_phase_a_abs_delta_floor: float = 0.04
    allowed_step_reward_terms: List[str] = field(default_factory=lambda: [
        "planning_embb_rate_delta_reward",
        "phase0_baseline_power_penalty",
        "schedule_success",
        "urgency_bonus",
        "embb_damage",
        "power_penalty",
        "step_embb_rate_deficit_penalty",
        "conditional_overlay_regret_penalty",
        "conditional_mode_regret_penalty",
        "soft_paired_mode_regret_penalty",
        "overlay_power_surcharge",
    ])
    allowed_terminal_reward_terms: List[str] = field(default_factory=lambda: [
        "terminal_embb_rate",
        "terminal_urllc_admission",
        "terminal_embb_min_rate_satisfaction_bonus",
        "terminal_embb_rate_guardrail_penalty",
        "terminal_total_power_budget_penalty",
        "terminal_phase_a_raw_saturation_penalty",
    ])


@dataclass
class ShieldConfig:
    """Safety and feasibility controls."""

    enable_action_masking: bool = True
    enable_feasibility_shield: bool = True
    apply_joint_reliability_rewrite: bool = True
    apply_joint_minrate_rewrite: bool = False
    enable_greedy_fallback: bool = False
    force_power_to_feasible_minimum: bool = True
    resolve_packet_collisions: bool = False
    allow_mode_correction: bool = False
    force_overlay_when_better: bool = False
    force_overlay_utility_margin: float = 0.0
    # Optional execution-time URLLC transmit-power cap (watts). When >0,
    # modes whose minimum required power exceeds this cap are treated as
    # infeasible by the shield, and execution is additionally clipped to this
    # same bound inside the environment power projection path.
    effective_urllc_power_cap_w: float = 0.0


@dataclass
class EnvAdapterConfig:
    """How the RL environment is layered on top of the current simulator."""

    phase: str = "phase_a_coexistence_only"
    max_packets_per_step_view: int = 6
    normalize_local_observation: bool = True
    normalize_global_observation: bool = True
    early_terminate_when_all_packets_scheduled: bool = False
    # Runtime speedup for greedy-share experiments:
    # when the per-episode share budget is exhausted, end episode early because
    # no more URLLC admits can be accepted under the cap.
    early_terminate_when_share_budget_exhausted: bool = True
    keep_unscheduled_packets_as_terminal_penalty: bool = True
    # Candidate-supply controls:
    # - False: packet is only visible at its release minislot (legacy non-carryover behavior).
    # - True: packet stays visible from release minislot until scheduled or episode end.
    allow_packet_carryover_across_minislots: bool = True
    # Smart carryover pruning (active only when allow_packet_carryover_across_minislots=True):
    # - If a packet has been infeasible for K consecutive minislots, drop it.
    # - Also drop packets older than TTL minislots from release.
    # Set to <=0 to disable each rule.
    carryover_max_consecutive_infeasible: int = 0
    carryover_packet_ttl_minislots: int = 8
    carryover_prune_min_age_minislots: int = 1
    use_all_uavs_as_candidate_servers: bool = False
    include_greedy_reference_in_obs: bool = False
    multi_rb_agents: bool = False
    learn_embb_baseline: bool = False
    learn_phase0_embb_power: bool = True
    # Phase-0 eMBB power parameterization:
    # - "delta_scale": legacy per-RB residual scale around 1.0
    # - "bounded_scale": direct per-RB scale in [embb_power_scale_min, embb_power_scale_max]
    # - "user_budget_weight": per-RB raw weight in [0,1], projected so that
    #   each eMBB user's total RB power stays within its user power budget
    phase0_embb_power_parameterization: str = "delta_scale"
    # When True, Phase-0 eMBB power learning keeps each served eMBB user's
    # total transmit power fixed at its power limit and uses the per-RB power
    # head only to redistribute that fixed budget across the user's assigned RBs.
    phase0_fixed_total_user_power_split: bool = False
    include_phase0_selective_power_obs: bool = False
    force_embb_owner_per_rb: bool = True
    # Debug: freeze Phase-0 owner learning to the baseline snapshot owner map.
    freeze_phase0_owner_to_snapshot: bool = False
    # Phase-0 owner fallback behavior when the policy selects a null/invalid owner option.
    # - "candidate0": fall back to the first baseline candidate (legacy behavior when `force_embb_owner_per_rb=True`)
    # - "keep_snapshot": keep the fixed snapshot owner (no implicit greedy fallback)
    # - "keep_current": keep the current owner map entry (no implicit greedy fallback)
    # - "resample_valid": sample a valid non-null owner option from the current mask/candidates
    # - "keep_null": keep owner=-1 (do not restore snapshot)
    # - "sample_valid_non_snapshot": sample a valid owner that differs from snapshot; fallback to null
    # - "none": allow owner=-1 (may reduce feasible eMBB transmission)
    phase0_owner_fallback_policy: str = "candidate0"
    # Snapshot leakage control for Phase-0 owner pipeline.
    # These default to True for backward compatibility, but can be forced False in debug experiments
    # to ensure the MAPPO owner pipeline does not reference any fixed baseline snapshot.
    owner_snapshot_in_observation: bool = True
    owner_snapshot_used_for_init: bool = True
    owner_snapshot_used_for_fallback: bool = True
    owner_snapshot_used_for_reward: bool = True
    # Snapshot/greedy is baseline-only; never use restore-to-snapshot as a hard target.
    disable_snapshot_imitation: bool = True
    allow_phase_a_embb_power_adjustment: bool = False
    allow_phase_a_power_on_keep: bool = False
    # Greedy-only URLLC share gate (baseline ablation):
    # cap URLLC admission by eMBB loss share relative to phase-0 snapshot baseline.
    # - "none": disabled
    # - "fixed_share": enforce candidate-level eMBB loss ratio cap:
    #                  (baseline_rate - candidate_rate) / baseline_rate <= greedy_urllc_share_ratio
    greedy_urllc_share_mode: str = "none"
    greedy_urllc_share_ratio: float = 0.0
    # Optional report-time fixed reference baseline for share semantics.
    # Keys are load values (e.g. 5.0, 10.0), values are baseline pre-URLLC eMBB throughput in Mbps.
    # When provided, hard-feasible greedy share cap is anchored to this fixed curve
    # instead of the run-local dynamic reference.
    greedy_share_reference_pre_mbps_by_load: Dict[float, float] = field(default_factory=dict)
    # Hard-feasible greedy speed-up:
    # prefilter candidate (packet,mode) pairs by lowest estimated eMBB loss,
    # then run full feasibility checks only on the top-K pairs.
    # Set <=0 to disable.
    greedy_hf_prefilter_topk: int = 0
    # Hard-feasible greedy: when True, ignore share-cap gating and evaluate
    # all feasible admissions purely by throughput-loss objective.
    hard_feasible_disable_share_cap: bool = True
    # When True, relax prefilter masks for hard-feasible greedy diagnostics:
    # expose candidate-mode pairs to HF evaluation first, then enforce hard
    # feasibility inside `hard_feasible_throughput_greedy_action`.
    greedy_hf_relax_prefilter_mask: bool = False
    # Report-time hard-feasible greedy feasibility gate overrides (optional).
    # Set <=0 to keep the underlying AlgorithmConfig defaults.
    greedy_hf_min_noma_gain_ratio_override: float = -1.0
    # Set to <= -100 to keep the underlying AlgorithmConfig default.
    greedy_hf_embb_min_sic_snir_db_override: float = -100.0
    # When True, hard_feasible_throughput_greedy enforces eMBB min-rate as a
    # strict feasibility gate before admitting URLLC.
    greedy_hf_enforce_min_rate_hard_gate: bool = False
    # When True, hard_feasible greedy requires current pre-admission eMBB rates
    # to satisfy min-rate for all eMBB users before entering throughput
    # candidate comparison. If unmet, KEEP is selected directly.
    greedy_hf_require_pre_admission_all_embb_min_rate: bool = False
    # When True, Phase-A admission feasibility protects the fixed Phase-0
    # eMBB user set that was both non-blocked and already above min-rate.
    # This applies to both greedy masking/gating and MAPPO action masks.
    phase_a_protect_phase0_satisfied_embb_users: bool = True
    # Build eMBB baseline in two stages:
    # 1) min-rate feasibility-first allocation
    # 2) throughput enhancement for remaining RBs
    phase0_embb_baseline_minrate_first: bool = False
    # How to choose the per-user Phase-0 serving UAV for eMBB baseline builders:
    # - channel_best: keep the reset-time strongest-channel UAV association
    # - throughput:   choose the UAV with the largest estimated standalone eMBB throughput
    phase0_embb_uav_assignment_mode: str = "channel_best"
    # Optional geometry/topology profile applied before simulation/channel objects are built.
    # Empty string keeps the legacy deployment.
    geometry_profile: str = ""
    # Export per-eMBB-user rate arrays in report metrics (large payload).
    report_export_embb_user_rates: bool = False
    # URLLC Poisson arrival semantics:
    # - False: urllc_poisson_rate is total slot-level arrival rate (legacy behavior)
    # - True:  urllc_poisson_rate is per-URLLC-user slot-level arrival rate, total scales with user count
    # New default for current greedy/report line: True (homogeneous per-user lambda0).
    urllc_poisson_rate_is_per_user: bool = True
    # Legacy arrival-rate interpretation toggle:
    # - False: urllc_poisson_rate is an episode-level lambda and is evenly spread
    #   across minislots at reset time.
    # - True:  urllc_poisson_rate is already a minislot-level lambda, matching
    #   older report lines whose total arrivals scaled with num_minislots.
    urllc_poisson_rate_is_slot_level: bool = False
    # URLLC arrival model:
    # - "full_buffer": every URLLC user sends exactly one packet per minislot
    # - "bernoulli": each URLLC user independently either sends 0/1 packet per minislot
    # - "poisson": legacy count-based Poisson arrival model
    urllc_arrival_mode: str = "full_buffer"
    # When urllc_arrival_mode == "bernoulli", each URLLC user independently
    # transmits in each minislot with this fixed probability.
    urllc_bernoulli_tx_prob: float = 0.5
    # When nested-load user subsets are enabled, sample per-class (eMBB/URLLC)
    # user indices with near-equal per-UAV counts to reduce association skew noise.
    nested_balance_user_split_across_uavs: bool = True
    # When True under nested-load mode, reuse exactly the same selected user
    # subset indices for every episode within the same env instance.
    # This isolates load/mix effects from per-episode subset re-sampling noise.
    nested_fixed_user_subset_across_episodes: bool = False
    # When True under nested-load report sweeps, reuse the same canonical
    # URLLC/eMBB user ordering across different load buckets. Each load still
    # takes its own class-wise prefix, but the underlying mother-scene ordering
    # is held fixed to reduce cross-load subset jitter.
    nested_fixed_user_subset_across_loads: bool = False
    # Hard cap for total URLLC packets generated per episode.
    # Set <=0 to disable capping.
    urllc_max_packets_per_episode: int = 0
    # When there are URLLC candidates for the current decision cell, disallow KEEP.
    # This applies to both MAPPO and greedy paths via shared action masks.
    disallow_keep_when_urllc_pending: bool = True
    # Optional report/compare override for user composition ratio.
    # < 0 disables override. [0,1] maps to URLLC user ratio in density scenario setup.
    urllc_user_ratio_override: float = -1.0
    # Optional report/compare-time multiplicative scale on the baseline eMBB
    # user power cap. This is applied in linear power domain when the env is
    # built, before any per-RB equal split logic. Example: 0.8 means each
    # baseline eMBB user budget becomes 0.8x of the original budget.
    baseline_embb_power_cap_scale: float = 1.0
    # Report/debug option: keep topology association fixed across episodes for
    # the same environment instance (typically one load bucket in report sweep).
    freeze_association_across_episodes: bool = False
    # Report/debug option: keep channel gains fixed across episodes; only
    # URLLC arrivals vary with per-episode random seed.
    freeze_channel_gains_across_episodes: bool = False
    # Use a small deterministic mother-scene bank during training/debug.
    # Each reset seed maps to one cached scene id in [0, K-1].
    # Set <= 0 to disable.
    mother_topology_scene_bank_size: int = 0
    # Optional offset so multiple experiments can use disjoint scene banks.
    mother_topology_scene_bank_seed_offset: int = 0
    include_frontier_progress_obs: bool = False
    include_quota_progress_obs: bool = False
    include_rb_summary_observation: bool = True
    simplified_rb_summary_observation: bool = False
    # Optional Phase-A observation augmentation:
    # expose current global eMBB retention/min-rate health so the policy can
    # judge how much margin remains before admitting more URLLC packets.
    include_global_embb_health_in_obs: bool = False
    # Optional candidate augmentation:
    # expose per-candidate global eMBB retention/intercell consequences for
    # overlay and puncture directly in the observation instead of relying only
    # on local proxy utilities/losses.
    include_candidate_global_consequence_in_obs: bool = False
    # Optional candidate augmentation:
    # expose explicit interference/SINR decomposition in the observation.
    include_candidate_interference_context_in_obs: bool = False
    # Legacy-compatibility toggle: newer code can project the partial-reuse
    # pattern directly into the fixed eMBB baseline owner/rate tensors before
    # Phase-A starts. Keep this off by default so clean training stays closer
    # to the older short-run behavior unless a preset explicitly opts in.
    apply_partial_reuse_to_fixed_baseline_state: bool = False
    phase_a_embb_power_delta_values: List[float] = field(default_factory=list)
    disable_phase_a_embb_power_projection_for_debug: bool = False
    phase_a_embb_power_scale_bound_relax: float = 1.0
    # When <= 0 or < 1.0, defaults to phase_a_embb_power_scale_bound_relax at runtime.
    phase_a_embb_power_scale_floor_relax: float = 0.0
    phase_a_embb_power_scale_cap_relax: float = 0.0
    # Phase-A eMBB power repair: negative-only (do not allow power increases).
    phase_a_negative_only_embb_power_repair: bool = True
    phase_a_embb_power_max_downscale_per_step: float = 0.05
    phase_a_positive_boost_cap: float = 0.10
    phase_a_power_guard_floor_margin: float = 0.02
    phase0_owner_guard_enabled: bool = False
    phase0_owner_max_change_ratio: float = 1.0
    phase0_owner_change_warmup_enabled: bool = False
    phase0_owner_change_ratio_start: float = 0.05
    phase0_owner_change_ratio_end: float = 0.30
    phase0_owner_change_warmup_iters: int = 1000
    phase0_owner_mask_pruning_enabled: bool = False
    phase0_owner_positive_only_gate_enabled: bool = True
    phase0_owner_soft_safety_commit_enabled: bool = False
    phase0_owner_objective_mode: str = "local_mixed"  # "local_mixed" or "global_delta_guarded"
    phase0_owner_objective_eps: float = 1.0e-9
    phase0_owner_objective_global_rate_normalizer_bps: float = 1.0e6
    phase0_owner_objective_w_service: float = 1.75
    phase0_owner_objective_w_minrate: float = 1.50
    phase0_owner_objective_w_rate: float = 0.50
    phase0_owner_objective_w_intercell: float = 1.50
    phase0_owner_objective_w_power: float = 0.20
    phase0_owner_objective_w_harm: float = 0.50
    owner_objective_relax_eps: float = 0.01
    owner_objective_adaptive_k: float = 0.7
    owner_objective_relax_margin: float = 0.5
    owner_max_negative_accept_ratio: float = 0.30
    phase0_owner_soft_negative_accept_ratio: float = 0.20
    phase0_owner_soft_negative_objective_floor: float = -0.10
    phase0_owner_hard_negative_objective_floor: float = -0.75
    phase0_owner_mask_prune_hard_negative_only: bool = False
    owner_service_drop_tol: float = 0.01
    owner_intercell_increase_tol: float = 0.02
    phase0_owner_change_budget_mode: str = "committed_only"  # "committed_only" or "full_snapshot_legacy"
    phase0_owner_projected_rate_floor_ratio: float = 0.0
    phase0_owner_projected_power_ceiling_ratio: float = float("inf")
    phase0_owner_rewrite_to_snapshot_on_violation: bool = True
    # Phase-0 owner service/rate preserving guards (snapshot-only internal projections; never exposed to policy).
    phase0_owner_service_preserve_guard: bool = False
    phase0_owner_rate_preserve_guard: bool = False
    # Aliases for newer experiment presets (kept for clarity; wired as OR with the preserve guards).
    phase0_owner_service_gain_guard: bool = False
    phase0_owner_allow_change_only_if_projected_service_not_worse: bool = False
    phase0_owner_allow_change_only_if_projected_minrate_not_worse: bool = False
    phase0_owner_guard_scope: str = "per_rb"  # "per_rb" or "global"
    phase0_owner_service_floor_count_ratio: float = 1.00
    phase0_owner_min_rate_floor_count_ratio: float = 1.00
    # When guard violation happens and rewrite_to_snapshot_on_violation=True, choose how to recover.
    # - "snapshot": restore to snapshot owners (legacy)
    # - "best_valid": search a best-effort valid owner map for this RB column (service/min-rate/sum-rate objective)
    phase0_owner_guard_violation_fallback: str = "snapshot"
    # Finalize-time snapshot rewrite controls for Phase-0 owner maps.
    # These gates are narrower than the runtime owner guard above: they control
    # whether snapshot-derived min-rate locks / snapshot restore fallbacks are
    # applied inside `_finalize_embb_baseline_from_policy()`.
    phase0_finalize_apply_snapshot_minrate_lock: bool = True
    phase0_finalize_restore_snapshot_on_minrate_count_regression: bool = True
    phase0_finalize_restore_snapshot_on_minrate_infeasible: bool = True
    phase0_finalize_enable_deficit_repair: bool = True

    # Inter-cell aware power projection (optional; used by service+interference repair presets).
    intercell_aware_power_projection: bool = False
    max_total_power_ratio_to_greedy_by_load: Dict[float, float] = field(default_factory=dict)
    # Action-level intercell guard (Phase-A): mask/penalize high-intercell candidates to avoid relying only on terminal penalties.
    enable_action_intercell_guard: bool = False
    action_intercell_guard_ratio_to_running_min: float = 1.25
    action_intercell_guard_ratio_to_local_min: float = 1.25
    action_intercell_guard_keep_best_feasible: bool = True
    # Hard admission guards (Phase-A): remove high-damage admit options at mask time.
    # Set thresholds <= 0 to disable each guard.
    enable_admission_hard_guards: bool = True
    admission_hard_guard_max_puncture_loss_mbps: float = 6.5
    admission_hard_guard_max_intercell_cost_w: float = 1.0e-9
    # Two-stage guard:
    # - soft threshold: penalize but still allow.
    # - hard threshold: mask out (legacy behavior).
    admission_hard_guard_soft_ratio: float = 0.85
    admission_hard_guard_hard_ratio: float = 1.00
    # Training-only jitter around thresholds to reduce overfitting to fixed cutoffs.
    admission_hard_guard_train_jitter_ratio: float = 0.0
    # Optional load-aware overrides (nearest-load bucket). Empty => use scalar defaults above.
    admission_hard_guard_max_puncture_loss_mbps_by_load: Dict[float, float] = field(default_factory=dict)
    admission_hard_guard_max_intercell_cost_w_by_load: Dict[float, float] = field(default_factory=dict)
    admission_hard_guard_apply_to_overlay: bool = True
    admission_hard_guard_apply_to_puncture: bool = True
    # Structural mode guard for high-load stress regimes:
    # when feasible puncture candidates exist, suppress most overlay choices and
    # keep only exceptionally strong overlay candidates. This is stricter than
    # reward shaping and is intended to prevent overlay-heavy local optima.
    enable_overlay_dominance_guard: bool = False
    overlay_dominance_guard_load_floor: float = 0.0
    overlay_dominance_guard_min_overlay_retention: float = 0.0
    overlay_dominance_guard_max_overlay_vs_puncture_intercell_ratio: float = 1.0
    good_overlay_retention_threshold: float = 0.85
    good_overlay_intercell_ratio_to_local_min: float = 1.5
    # Compare-time greedy-only overlay gate. Set <= 0 to disable.
    compare_greedy_overlay_retention_threshold: float = 0.0
    compare_pure_superposition_overlay_retention_threshold: float = 0.0
    # Supported snapshot builders:
    # - global_sumrate_only: Phase-0 pure aggregate eMBB sum-rate maximization
    # - global_throughput_consistent: throughput-oriented with extra consistency penalties
    # - global_pressure_aware: throughput with added service/pressure shaping
    # - deterministic_max_gain, balanced_round_robin, greedy
    fixed_embb_baseline_policy: str = "global_sumrate_only"
    embb_power_scale_min: float = 0.60
    embb_power_scale_max: float = 1.00
    # Overlay quality gates (throughput-aware). These make overlay feasible
    # only if it preserves enough eMBB rate in the current cell.
    min_overlay_retention: float = 0.0
    min_overlay_retained_rate_ratio: float = 0.0
    allow_negative_overlay_margin: bool = True
    enforce_throughput_positive_overlay: bool = False
    soft_overlay_retention_penalty: float = 0.10
    soft_overlay_ratio_penalty: float = 0.10
    soft_overlay_margin_penalty: float = 0.10
    joint_schedule_weight: float = 1.00
    joint_primary_match_bonus: float = 0.35
    joint_overlay_bonus: float = 0.35
    joint_overlay_margin_weight: float = 0.20
    joint_puncture_penalty: float = 0.55
    joint_embb_loss_weight: float = 1.60
    joint_contention_penalty: float = 0.35
    admission_target_soft_floor: float = 0.55


@dataclass
class RecurrentNetworkConfig:
    """Network sizes for the shared actor and centralized critic."""

    # When False, the policy/value networks become memoryless feedforward MLP encoders
    # while preserving the (actor_hidden, critic_hidden) interface expected by the trainer.
    use_recurrent: bool = True
    local_encoder_dim: int = 192
    global_encoder_dim: int = 192
    recurrent_hidden_dim: int = 192
    actor_hidden_dim: int = 192
    critic_hidden_dim: int = 192
    min_power_log_std: float = -5.0
    max_power_log_std: float = 1.0
    normalize_joint_log_prob_by_active_heads: bool = False


@dataclass
class TrainingConfig:
    """Training hyperparameters and workflow settings."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    aux_best_mode_coef: float = 0.00
    aux_overlay_feasible_coef: float = 0.12
    aux_best_packet_coef: float = 0.00
    teacher_guidance_decay_start_frac: float = 0.10
    teacher_guidance_decay_end_frac: float = 0.35
    teacher_guidance_final_scale: float = 0.00
    max_grad_norm: float = 10.0
    learning_rate: float = 2e-4
    device: str = "auto"

    total_iterations: int = 5000
    rollout_horizon: int = 256
    rollout_horizon_env_steps: int = 0
    num_rollout_envs: int = 1
    parallel_rollout_workers: int = 1
    rollout_worker_device: str = "cpu"
    disable_parallel_rollout: bool = False
    ppo_epochs: int = 4
    minibatch_size: int = 256
    bc_episodes: int = 0
    bc_epochs: int = 0
    bc_batch_size: int = 256
    bc_learning_rate: float = 1e-3
    bc_teacher_policy: str = "greedy_reference"
    greedy_fallback_warmup_iterations: int = 60
    aux_target_policy: str = "best_utility"
    train_seed: int = 42

    eval_every: int = 50
    eval_episodes: int = 20
    checkpoint_every: int = 50
    enable_timing_logs: bool = False
    # When True, skip heavyweight per-step debug metric collection in rollout
    # (owner/phase-A detailed diagnostics) and keep only core training KPIs.
    fast_metrics: bool = True
    eval_compare_modes: List[str] = field(default_factory=lambda: ["selected", "original", "matched", "throughput_feasible", "throughput_only", "channel_only"])
    early_mode_anchor_end_frac: float = 0.0
    mode_anchor_safe_puncture_loss_threshold: float = 0.0
    mode_anchor_overlay_margin_override: float = 0.0
    light_eval_every: int = 0
    full_eval_every: int = 0
    light_eval_loads: List[float] = field(default_factory=list)
    light_eval_episodes_per_load: int = 0
    full_eval_enabled_during_training: bool = False
    # Report-side speed toggle: when True, `sr_mappo.report` generates only
    # a minimal set of debug plots (core KPIs + a small lambda sweep).
    report_fast_debug: bool = False
    report_enable_lambda_sweep: bool = False
    report_lambda_sweep_load: float = 15.0
    report_lambda_sweep_values: List[float] = field(default_factory=lambda: [4.0, 8.0, 12.0, 16.0])
    report_lambda_sweep_episodes_per_lambda: int = 50
    experiment_line: str = "manual"
    selection_mode: str = "dual_metric"
    selection_baseline_mode: str = "matched_fixed_embb"
    selection_admission_floor: float = 0.0
    selection_admission_floor_by_load: Dict[float, float] = field(default_factory=dict)
    selection_admission_floor_ratio_to_baseline: float = 0.0
    checkpoint_eval_scope: str = "representative_load"
    checkpoint_eval_loads: List[float] = field(default_factory=list)
    checkpoint_eval_episodes_per_load: int = 1
    phase_a_embb_power_start_iteration: int = 0
    best_throughput_warmup_iterations: int = 0
    best_throughput_min_delta: float = 0.0
    selection_score_weights_by_load: Dict[float, float] = field(default_factory=dict)
    selection_throughput_ratio_floor_by_load: Dict[float, float] = field(default_factory=dict)
    # Per-load ratio floors versus selected greedy baseline (policy / baseline).
    selection_service_ratio_floor_by_load: Dict[float, float] = field(default_factory=dict)
    selection_minrate_ratio_floor_by_load: Dict[float, float] = field(default_factory=dict)
    selection_reliability_floor: float = 0.0
    selection_power_ratio_ceiling_by_load: Dict[float, float] = field(default_factory=dict)
    selection_puncture_ratio_ceiling: float = 1.0
    selection_puncture_ratio_floor_by_load: Dict[float, float] = field(default_factory=dict)
    selection_overlay_ratio_ceiling_by_load: Dict[float, float] = field(default_factory=dict)
    load_aware_objective: bool = False
    low_damage_admission_objective: bool = False
    greedy_baseline_mode: str = "matched_fixed_embb"
    frozen_greedy_metrics_path: str = ""

    sic_curriculum_start_db: float = -4.0
    sic_curriculum_end_db: float = 0.0
    sic_curriculum_end_frac: float = 0.50
    checkpoint_dir: str = "checkpoints"
    run_name: str = "sr_mappo_phase_a"
    save_best_only: bool = True
    progress_every: int = 20
    keep_best_non_worse_than_greedy: bool = False
    non_worse_power_tolerance: float = 1.20
    non_worse_rate_ratio: float = 0.98
    non_worse_admission_gap: float = -0.01
    required_non_worse_fraction: float = 0.83

    use_load_curriculum: bool = True
    curriculum_stage_iterations: int = 40
    curriculum_loads: List[float] = field(default_factory=lambda: [9.0, 12.0, 15.0, 18.0, 21.0, 24.0])
    bc_loads: List[float] = field(default_factory=lambda: [9.0, 12.0, 15.0, 18.0, 21.0, 24.0])
    eval_loads: List[float] = field(default_factory=lambda: [9.0, 12.0, 15.0, 18.0, 21.0, 24.0])
    coarse_eval_loads: List[float] = field(default_factory=lambda: [9.0, 12.0, 15.0, 18.0, 21.0, 24.0])
    dense_eval_loads: List[float] = field(default_factory=lambda: [9.0, 12.0, 15.0, 18.0, 21.0, 24.0])
    eval_episodes_per_load: int = 6
    eval_replicas: int = 5
    puncture_loss_ceiling_by_load: Dict[float, float] = field(default_factory=dict)
    overlay_retention_gate_by_load: Dict[float, float] = field(default_factory=dict)
    use_teacher_distillation: bool = False
    teacher_policy: str = "channel_only_greedy"
    teacher_distill_coef_start: float = 0.0
    teacher_distill_coef_end: float = 0.0
    teacher_distill_end_frac: float = 0.0
    teacher_admission_loss_weight: float = 0.0
    teacher_mode_loss_weight: float = 0.0
    teacher_only_positive_gap: bool = True
    teacher_only_feasible_action: bool = True
    teacher_load_weights: Dict[float, float] = field(default_factory=dict)
    teacher_prefer_puncture_load_floor: float = 0.0
    teacher_prefer_puncture_weights_by_load: Dict[float, float] = field(default_factory=dict)
    primary_checkpoint_preference: str = "best_throughput"
    require_primary_checkpoint_match: bool = False
    use_greedy_reference_bc: bool = False
    greedy_bc_coef_start: float = 0.0
    greedy_bc_coef_end: float = 0.0
    greedy_bc_end_frac: float = 0.0
    greedy_bc_warmup_iters: int = 0
    greedy_bc_mode_weight: float = 0.0
    greedy_bc_packet_weight: float = 0.0
    greedy_bc_owner_weight: float = 0.0
    greedy_bc_only_when_feasible: bool = True
    greedy_bc_only_positive_gap: bool = True
    greedy_bc_load_weights: Dict[float, float] = field(default_factory=dict)
    use_frontier_mode_anchor: bool = False
    frontier_mode_anchor_weight: float = 0.0
    frontier_puncture_floor_by_load: Dict[float, float] = field(default_factory=dict)
    frontier_overlay_ceiling_by_load: Dict[float, float] = field(default_factory=dict)
    frontier_oracle_admission_floor_by_load: Dict[float, float] = field(default_factory=dict)
    use_phase_a_embb_power_anchor: bool = True
    phase_a_embb_power_anchor_weight: float = 0.50
    phase_a_embb_power_anchor_start_iteration: int = 0
    phase_a_embb_power_anchor_load_weights: Dict[float, float] = field(default_factory=dict)
    phase_a_embb_power_anchor_min_retention: float = 0.0
    phase_a_embb_power_anchor_positive_gap_only: bool = True
    # Phase-A power saturation regularization (loss-level; optional).
    # Applies only on Phase-A decisions (phase_a_mask==1).
    phase_a_embb_power_pre_tanh_l1_reg_weight: float = 0.0
    phase_a_embb_power_tanh_tail_reg_weight: float = 0.0
    phase_a_embb_power_tanh_tail_threshold: float = 0.6
    multiload_frontier_power_penalty_weight: float = 0.0
    stable_phase_start_iteration: int = 0
    stable_phase_actor_lr_scale: float = 1.0
    stable_phase_entropy_coef_final: float = 0.0
    stable_phase_clip_ratio_final: float = 0.2
    balanced_checkpoint_throughput_weight: float = 0.80
    balanced_checkpoint_admission_weight: float = 0.20
    balanced_checkpoint_power_penalty_weight: float = 0.0
    clean_eval_embb_blocked_weight: float = 0.0
    clean_eval_urllc_blocked_weight: float = 0.0
    clean_eval_power_weight: float = 0.0
    clean_eval_throughput_weight: float = 0.0
    clean_eval_admission_weight: float = 0.0
    clean_eval_minrate_weight: float = 0.0
    clean_eval_phase0_blocked_weight: float = 0.0
    clean_eval_phase0_partial_minrate_weight: float = 0.0
    clean_eval_final_blocked_weight: float = 0.0
    clean_eval_phasea_new_blocked_weight: float = 0.0
    clean_eval_intercell_over_noise_weight: float = 0.0
    clean_eval_intercell_over_noise_normalizer: float = 1.0e4
    clean_eval_phase0_refill_gain_weight: float = 0.0
    clean_eval_phase0_refill_intercell_weight: float = 0.0
    clean_eval_jain_weight: float = 0.0
    clean_eval_5th_percentile_weight: float = 0.0
    clean_eval_5th_percentile_normalizer_mbps: float = 1.0
    clean_eval_throughput_floor_ratio: float = 0.0
    clean_eval_throughput_floor_penalty_weight: float = 0.0
    hardest_load_sampling_bias: float = 0.70
    second_hardest_load_sampling_bias: float = 0.20
    clean_stress_eval_enabled: bool = False
    clean_stress_eval_target_load: float = 24.0
    clean_stress_eval_lambdas: List[float] = field(default_factory=lambda: [5.0, 7.0, 9.0])
    clean_stress_eval_episodes_per_lambda: int = 2
    clean_stress_eval_embb_rate_weight: float = 1.0
    clean_stress_eval_admission_weight: float = 22.0
    clean_stress_eval_minrate_weight: float = 28.0
    clean_stress_eval_minrate_shortfall_penalty_weight: float = 42.0
    clean_stress_eval_power_penalty_weight: float = 0.0
    clean_stress_eval_packet_weight: float = 0.10
    clean_stress_eval_overlay_penalty_weight: float = 0.0
    # Preserve a few eval-time checkpoints so long runs can be stress-tested at
    # earlier operating points instead of only the final nominal-best model.
    clean_eval_checkpoint_iterations: List[int] = field(default_factory=lambda: [80, 160, 320, 640])
    # Also preserve fixed-interval eval checkpoints for long-run plateau checks.
    clean_eval_checkpoint_interval: int = 2000
    clean_eval_checkpoint_start_iteration: int = 2000
    # Flush the full JSON history file at a lower cadence than the per-iteration
    # JSONL append path to avoid repeated full rewrites during long runs.
    clean_history_flush_every: int = 50


@dataclass
class SRMAPPOConfig:
    """Top-level config for the SR-MAPPO package."""

    name: str = "Shielded Recurrent Action-Masked MAPPO"
    action: HybridActionConfig = field(default_factory=HybridActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    shield: ShieldConfig = field(default_factory=ShieldConfig)
    env: EnvAdapterConfig = field(default_factory=EnvAdapterConfig)
    network: RecurrentNetworkConfig = field(default_factory=RecurrentNetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def torch_load_checkpoint(path: str | Path, map_location: Any = "cpu") -> Any:
    """Load trusted SR-MAPPO checkpoints across PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def cfg_from_dict(data: Dict[str, Any] | None) -> SRMAPPOConfig:
    """Rebuild a config object from a checkpoint payload."""
    cfg = SRMAPPOConfig()
    if not data:
        return cfg
    if isinstance(data, SRMAPPOConfig):
        return data
    if "name" in data:
        cfg.name = str(data["name"])
    for section in ("action", "reward", "shield", "env", "network", "training"):
        section_data = data.get(section, {})
        section_obj = getattr(cfg, section)
        if not isinstance(section_data, dict):
            continue
        for key, value in section_data.items():
            if hasattr(section_obj, key):
                setattr(section_obj, key, value)
    # Backward compatibility: older v32 checkpoints were saved before the
    # phase-A progress-observation toggles were serialized. Those runs did
    # train with both frontier and quota progress features enabled, so we
    # restore that behavior when loading legacy checkpoints for report/eval.
    run_name = str(getattr(cfg.training, "run_name", "") or "")
    experiment_line = str(getattr(cfg.training, "experiment_line", "") or "")
    is_legacy_v32_progress_run = (
        "throughput_full_mappo_v32_frontier_progress_obs_tp_stable_v1" in experiment_line
        or run_name.startswith("sr_mappo_tp_full_mappo_v32_frontier_progress_obs_tp_stable_v1")
    )
    env_data = data.get("env", {}) if isinstance(data.get("env", {}), dict) else {}
    if is_legacy_v32_progress_run:
        if "include_frontier_progress_obs" not in env_data:
            cfg.env.include_frontier_progress_obs = True
        if "include_quota_progress_obs" not in env_data:
            cfg.env.include_quota_progress_obs = True
    return cfg

