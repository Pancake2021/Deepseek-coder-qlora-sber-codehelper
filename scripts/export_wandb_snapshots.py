import json
from pathlib import Path

import matplotlib.pyplot as plt

RUNS = [
    {
        'id': 'om0hle0c',
        'name': 'wandb-demo-train',
        'path': Path('docs/wandb/runs/om0hle0c/wandb-summary.json'),
        'url': 'https://wandb.ai/pankeevgleb2003-samara-state-aerospace-university/audit-code-assistant/runs/om0hle0c',
    },
    {
        'id': 'ny31d7od',
        'name': 'wandb-demo-eval',
        'path': Path('docs/wandb/runs/ny31d7od/wandb-summary.json'),
        'url': 'https://wandb.ai/pankeevgleb2003-samara-state-aerospace-university/audit-code-assistant/runs/ny31d7od',
    },
]

OUT = Path('docs/wandb/screenshots')
OUT.mkdir(parents=True, exist_ok=True)


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def build_metric_card(run: dict, summary: dict) -> None:
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    ax.axis('off')

    lines = [
        f"Run: {run['name']} ({run['id']})",
        f"URL: {run['url']}",
        '',
    ]

    preferred = [
        'train_loss',
        'train_runtime',
        'train_steps_per_second',
        'train_samples_per_second',
        'avg_token_f1',
        'count',
        'train/epoch',
        'train/global_step',
    ]

    for key in preferred:
        if key in summary:
            lines.append(f"{key}: {summary[key]}")

    lines.append('')
    lines.append('Raw summary fields:')
    for key in sorted(summary.keys()):
        if key in preferred or key.startswith('_'):
            continue
        lines.append(f"{key}: {summary[key]}")

    ax.text(
        0.02,
        0.98,
        '\n'.join(lines),
        va='top',
        ha='left',
        family='monospace',
        fontsize=10,
    )
    fig.suptitle('W&B Run Snapshot', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / f"{run['id']}_card.png")
    plt.close(fig)


def build_comparison_chart(rows: list[tuple[str, float]]) -> None:
    if not rows:
        return
    names = [x[0] for x in rows]
    values = [x[1] for x in rows]

    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    bars = ax.bar(names, values, color=['#2E86AB', '#F18F01'])
    ax.set_ylabel('Value')
    ax.set_title('W&B Demo Metrics Snapshot')
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f'{value:.4f}', ha='center', va='bottom', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'runs_comparison.png')
    plt.close(fig)


def main() -> None:
    comparison = []
    for run in RUNS:
        summary = load_summary(run['path'])
        build_metric_card(run, summary)
        if 'train_loss' in summary:
            comparison.append((run['name'] + ':train_loss', float(summary['train_loss'])))
        if 'avg_token_f1' in summary:
            comparison.append((run['name'] + ':avg_token_f1', float(summary['avg_token_f1'])))

    build_comparison_chart(comparison)


if __name__ == '__main__':
    main()
