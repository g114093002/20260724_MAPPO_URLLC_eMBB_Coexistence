# 20260724 MAPPO URLLC-eMBB Coexistence Backup

This repository is a backup of the code and key checkpoint used for the
URLLC-eMBB coexistence project.

## Included checkpoint

- `checkpoints/clean_mappo/sr_mappo_tp_full_mappo_v17zza_embb_qos_rebalance_v1_clean_best_eval.pt`

Source workspace date:

- July 24, 2026

Original local path:

- `D:\URLLC_eMBB_Coexisting\checkpoints\clean_mappo\sr_mappo_tp_full_mappo_v17zza_embb_qos_rebalance_v1_clean_best_eval.pt`

## Required project structure

The code assumes that `sr_mappo` and `Greedy` are sibling folders under the
same project root:

```text
<project_root>/
  Greedy/
  sr_mappo/
  checkpoints/
```

This matters because `sr_mappo/_bootstrap.py` automatically adds the Greedy
folder to `sys.path`, and `sr_mappo/env.py` directly imports several modules
from `Greedy/`.

## Recommended environment

This backup was last verified on Windows with:

- Python `3.11.5`
- `numpy==1.26.4`
- `scipy==1.11.3`
- `matplotlib==3.10.6`
- `torch==2.8.0+cu126`
- `tqdm==4.66.5`

Minimum Greedy-side requirements already present in the original project:

- `numpy>=1.21.0`
- `scipy>=1.7.0`
- `matplotlib>=3.4.0`

If you want the closest reproduction, use the exact versions above instead of
only the minimum versions.

## Suggested installation

Create a fresh environment, then install at least:

```bash
pip install -r requirements_repro.txt
```

Install PyTorch separately according to your machine:

- CUDA machine: install a Torch build compatible with your CUDA runtime
- CPU-only machine: install the CPU build of Torch

The original machine used:

```text
torch 2.8.0+cu126
```

If you want the closest reproduction path, use:

```bash
pip install -r requirements_repro.txt
pip install torch==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```

## Core code dependencies

To run the MAPPO checkpoint successfully, these code paths are essential:

- `sr_mappo/`
- `Greedy/`
- `checkpoints/clean_mappo/sr_mappo_tp_full_mappo_v17zza_embb_qos_rebalance_v1_clean_best_eval.pt`

Important Greedy modules used by `sr_mappo`:

- `Greedy/config.py`
- `Greedy/channel_model.py`
- `Greedy/capacity_models.py`
- `Greedy/resource_allocator.py`
- `Greedy/simulation.py`

Important MAPPO-side entry points:

- `sr_mappo/run_fixed_user_blocklength_compare.py`
- `sr_mappo/unified_policy_runner.py`
- `sr_mappo/env.py`
- `sr_mappo/networks.py`
- `sr_mappo/evaluate.py`
- `sr_mappo/config.py`

## Basic reproduction command

From the project root, an example MAPPO evaluation command is:

```bash
python -m sr_mappo.run_fixed_user_blocklength_compare ^
  --policies mappo ^
  --mappo-checkpoint "checkpoints\clean_mappo\sr_mappo_tp_full_mappo_v17zza_embb_qos_rebalance_v1_clean_best_eval.pt" ^
  --embb-users 10,20,30 ^
  --urllc-users 10,20,30 ^
  --packet-bits 24 ^
  --seeds 42 ^
  --episodes-per-channel-setting 1 ^
  --share-scene-across-packet-bits ^
  --out-dir "sr_mappo\results\debug_mappo_v17zza_best_eval_allU_k24"
```

On PowerShell, you may prefer writing it on one line.

## Notes

- Do not move `sr_mappo` away from `Greedy` unless you also update
  `sr_mappo/_bootstrap.py`.
- Old experiment outputs under `results/` were intentionally not fully backed
  up in this repository because they are much larger than the codebase.
- If exact reproduction matters, keep the same Python version, package versions,
  and checkpoint file.
