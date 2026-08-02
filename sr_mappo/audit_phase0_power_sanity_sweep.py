from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from .audit_phase0_power_sweep import run_power_sweep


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


def _parse_csv_floats(raw: str) -> List[float]:
    values: List[float] = []
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    if not values:
        raise ValueError("Expected at least one float value.")
    return values


def _best_result(records: List[Dict[str, float]], key: str) -> Dict[str, float]:
    if not records:
        return {}
    return dict(
        max(
            records,
            key=lambda item: (
                float(item.get(key, 0.0) or 0.0),
                float(item.get("embb_sum_rate_mbps", 0.0) or 0.0),
                float(item.get("urllc_admission", 0.0) or 0.0),
                -float(item.get("total_power_w", 0.0) or 0.0),
            ),
        )
    )


def run_sanity_sweep(
    *,
    checkpoint_path: str,
    embb_users: List[int],
    urllc_users: List[int],
    packet_bits: int,
    seeds: List[int],
    scales: List[float],
) -> Dict[str, object]:
    scenarios: List[Dict[str, object]] = []
    best_team_reward_scale_counts = {f"{float(scale):.3f}": 0 for scale in scales}
    best_embb_rate_scale_counts = {f"{float(scale):.3f}": 0 for scale in scales}

    for embb in embb_users:
        for urllc in urllc_users:
            for seed in seeds:
                payload = run_power_sweep(
                    checkpoint_path=str(checkpoint_path),
                    embb_users=int(embb),
                    urllc_users=int(urllc),
                    packet_bits=int(packet_bits),
                    seed=int(seed),
                    scales=[float(scale) for scale in scales],
                )
                results = list(payload.get("results", []) or [])
                best_team_reward = _best_result(results, "team_reward")
                best_embb_rate = _best_result(results, "embb_sum_rate_mbps")
                if best_team_reward:
                    best_team_reward_scale_counts[f"{float(best_team_reward['target_scale']):.3f}"] += 1
                if best_embb_rate:
                    best_embb_rate_scale_counts[f"{float(best_embb_rate['target_scale']):.3f}"] += 1
                scenarios.append(
                    {
                        "embb_users": int(embb),
                        "urllc_users": int(urllc),
                        "packet_bits": int(packet_bits),
                        "seed": int(seed),
                        "scene_id": payload.get("scene_id"),
                        "results": results,
                        "best_by_team_reward": best_team_reward,
                        "best_by_embb_rate": best_embb_rate,
                    }
                )

    return {
        "audit_type": "phase0_power_sanity_sweep",
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "embb_users": [int(x) for x in embb_users],
        "urllc_users": [int(x) for x in urllc_users],
        "packet_bits": int(packet_bits),
        "seeds": [int(x) for x in seeds],
        "scales": [float(x) for x in scales],
        "scenarios": scenarios,
        "aggregate": {
            "scenario_count": int(len(scenarios)),
            "best_team_reward_scale_counts": best_team_reward_scale_counts,
            "best_embb_rate_scale_counts": best_embb_rate_scale_counts,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Small multi-scene fixed-scale sanity sweep for Phase-0 power.")
    parser.add_argument("--checkpoint", required=True, help="Path to MAPPO checkpoint.")
    parser.add_argument("--embb-users", type=str, default="10", help="Comma-separated eMBB user counts.")
    parser.add_argument("--urllc-users", type=str, default="10,20,30", help="Comma-separated URLLC user counts.")
    parser.add_argument("--packet-bits", type=int, default=24)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46", help="Comma-separated seeds.")
    parser.add_argument("--scales", type=str, default="0.965,0.975,0.985,0.995,1.000")
    parser.add_argument("--out", required=True, help="JSON output path.")
    args = parser.parse_args()

    payload = run_sanity_sweep(
        checkpoint_path=str(args.checkpoint),
        embb_users=_parse_csv_ints(args.embb_users),
        urllc_users=_parse_csv_ints(args.urllc_users),
        packet_bits=int(args.packet_bits),
        seeds=_parse_csv_ints(args.seeds),
        scales=_parse_csv_floats(args.scales),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[PHASE0-POWER-SANITY-SWEEP] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
