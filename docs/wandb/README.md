# W&B Tracking Snapshots

Этот каталог хранит зафиксированные артефакты W&B run'ов для репозитория.

## Run links

- Train demo: https://wandb.ai/pankeevgleb2003-samara-state-aerospace-university/audit-code-assistant/runs/om0hle0c
- Eval demo: https://wandb.ai/pankeevgleb2003-samara-state-aerospace-university/audit-code-assistant/runs/ny31d7od

## Saved artifacts

- `runs/om0hle0c/`:
  - `config.yaml`
  - `wandb-summary.json`
  - `wandb-metadata.json`
- `runs/ny31d7od/`:
  - `config.yaml`
  - `wandb-summary.json`
  - `wandb-metadata.json`

## Screenshots

- `screenshots/om0hle0c_card.png` — snapshot train metrics
- `screenshots/ny31d7od_card.png` — snapshot eval metrics
- `screenshots/runs_comparison.png` — compact comparison chart

## Rebuild screenshots

```bash
/Users/glebpankeev/miniforge3/envs/audit-qlora/bin/python scripts/export_wandb_snapshots.py
```
