"""Plot one task and query metric from the Perceiver summary CSV."""

import argparse
import csv
import math
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.transforms import blended_transform_factory


SUMMARY_PATH = Path(__file__).resolve().parent / 'outputs' / 'summary.csv'
METADATA = {
    'task', 'query_scope', 'step', 'block', 'layer_in_block', 'stage',
    'n_samples', 'n_queries', 'n_features',
}
STYLES = {
    'initial': ('Initial queries', 'o', '#444444', 35),
    'cross_attention_residual': ('Cross-attention + residual', 'D', '#168b80', 39),
    'self_attention_residual': ('Self-attention + residual', 'o', '#287bb7', 23),
    'ffn_residual': ('FFN + residual', 'o', '#f17726', 17),
}
METRIC_LABELS = {
    'cosine_mean': 'Mean cosine similarity',
    'centered_cosine_mean': 'Mean centered cosine similarity',
    'centered_cosine_abs_mean': 'Mean absolute centered cosine similarity',
    'delta_cosine_mean': 'Change in mean cosine similarity',
    'pairwise_distance_rms': 'RMS pairwise distance',
}


def plot_metric(rows, task, scope, metric, output):
    rows = sorted(rows, key=lambda row: int(row['step']))
    steps = [int(row['step']) for row in rows]
    values = [float(row[metric]) if row[metric] else math.nan for row in rows]
    points = [(step, value) for step, value in zip(steps, values) if math.isfinite(value)]
    if not points:
        raise ValueError(f'{metric} has no finite values for {task} ({scope})')

    block_ends = {}
    for row in rows:
        if row['block']:
            block_ends[int(row['block'])] = int(row['step'])

    fig, ax = plt.subplots(figsize=(13.2, 5.9))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.85, bottom=0.22)
    band_transform = blended_transform_factory(ax.transData, ax.transAxes)
    left = steps[0]
    ticks = [left]
    for block, right in sorted(block_ends.items()):
        if (block - 1) % 2 == 0:
            ax.axvspan(left, right, color='#eef0f2', linewidth=0, zorder=0)
        ax.text((left + right) / 2, 1.012, f'S{block - 1}', transform=band_transform,
                ha='center', va='bottom', fontsize=11)
        ticks.append(right)
        left = right

    ax.plot(steps, values, color='#f17726', linewidth=1.6, zorder=2)
    for stage, (label, marker, color, size) in STYLES.items():
        stage_points = [
            (step, value) for row, step, value in zip(rows, steps, values)
            if row['stage'] == stage and math.isfinite(value)
        ]
        if not stage_points:
            continue
        step_values, metric_values = zip(*stage_points)
        ax.scatter(step_values, metric_values, marker=marker, color=color, s=size,
                   linewidths=0, label=label, zorder=3)

    final_step, final_value = points[-1]
    ax.scatter(final_step, final_value, facecolors='none', edgecolors='#444444',
               s=110, linewidths=1.4, zorder=4)
    ax.margins(y=0.13)
    low, high = ax.get_ylim()
    put_below = final_value > (low + high) / 2
    ax.annotate(f'{final_value:.5g}', (final_step, final_value),
                xytext=(-7, -14 if put_below else 14), textcoords='offset points',
                ha='right', va='top' if put_below else 'bottom',
                color='#d75d15', fontweight='bold', fontsize=12)

    ax.set_xticks(ticks)
    ax.set_xlim(steps[0] - 1, steps[-1] + 1)
    ax.set_xlabel('Forward step')
    ax.set_ylabel(METRIC_LABELS.get(metric, metric.replace('_', ' ').capitalize()))
    scope_label = 'all queries' if scope == 'all' else 'without CLS'
    fig.suptitle(f'{task} · {scope_label} · {rows[0]["n_samples"]} samples', fontsize=14)
    ax.grid(axis='y', linestyle='--', linewidth=0.8, color='#c8cdd0', alpha=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=SUMMARY_PATH)
    parser.add_argument('--task', default='BLCA_survival')
    parser.add_argument('--metric', default='cosine_mean')
    parser.add_argument('--query-scope', choices=('all', 'without_cls'), default='without_cls')
    parser.add_argument('--output', type=Path, help='Figure path, e.g. figure.png or figure.pdf')
    parser.add_argument('--list', action='store_true', help='List tasks and metrics in the CSV')
    args = parser.parse_args()

    try:
        with args.summary.open(newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            columns = reader.fieldnames or []
            if missing := METADATA.difference(columns):
                parser.error(f'missing summary columns: {", ".join(sorted(missing))}')
            metrics = [name for name in columns if name not in METADATA]
            rows = list(reader)
        tasks = sorted({row['task'] for row in rows})
        if args.list:
            print('Tasks:', ', '.join(tasks))
            print('Metrics:', *metrics, sep='\n  ')
            return
        if args.task not in tasks:
            parser.error(f'unknown task {args.task!r}. Choose from: {", ".join(tasks)}')
        if args.metric not in metrics:
            parser.error(f'unknown metric {args.metric!r}. Run with --list to see available metrics.')
        selected = [
            row for row in rows if row['task'] == args.task and row['query_scope'] == args.query_scope
        ]
        if not selected:
            parser.error(f'no rows for {args.task} ({args.query_scope})')
        output = args.output or args.summary.parent / (
            f'{args.task}_{args.query_scope}_{args.metric}.png'
        )
        plot_metric(selected, args.task, args.query_scope, args.metric, output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
