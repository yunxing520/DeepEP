"""Plot combined rank traces from the diagnostic EP64 graph."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch


# At each boundary use the last participating core on the last rank. The
# difference between adjacent boundaries is the exposed wall time, so overlap
# between the cube and vector work is counted once.
BOUNDARIES = [0, 1, 2, 3, 4, 5, 8, 10, 12, 13, 14, 16, 21, 17]
LABELS = ['Pack', 'RoCE out', 'Local ready', 'Route scan', 'Histogram', 'GET',
          'FC1 + SwiGLU', 'FC2 + plan', 'INT8 fold + PUT', 'Local wait', 'RoCE back', 'Final fold', 'CQ drain']
COLORS = ['#b9cfd6', '#156aa3', '#69aecb', '#138774', '#78c6a7', '#155d55',
          '#ea8a28', '#ffcd74', '#865dab', '#c2a6d8', '#283c70', '#ba4b61', '#716552']


def load_case(folder):
    reports = json.loads((folder / 'diagnostics.json').read_text())
    stamps, counters = [], []
    for rank in range(64):
        rows, totals = [], []
        for replay in range(len(reports['replay'])):
            with np.load(folder / 'trace' / f'rank_{rank}' / f'{replay}.npz') as archive:
                vectors = archive['cycles'][:, :56]
                # Earlier traces grouped completion waits into the final fold.
                if not vectors[:, :, 21].any():
                    vectors[:, :, 21] = vectors[:, :, 17]
                if (vectors[:, :, BOUNDARIES] <= 0).any():
                    raise ValueError(f'Missing AIV timestamps on rank {rank}')
                rows.append((vectors[:, :, BOUNDARIES] - archive['release'][:, None, None]) / archive['rate'])
                totals.append(vectors[:, :, 18:21])
        stamps.append(np.concatenate(rows))
        counters.append(np.concatenate(totals))
    stamps = np.stack(stamps, axis=1)
    counters = np.stack(counters, axis=1)
    if not (counters[..., 0].sum(2) * 6 == counters[..., 2].sum(2)).all():
        raise ValueError('Mismatch between routed rows and H256 activation jobs')
    return stamps, counters


def draw(folder, pdf):
    stamps, counters = load_case(folder)
    frontier = stamps.max(axis=(1, 2))
    elapsed = frontier[:, -1]
    order = elapsed.argsort()
    typical, tail = order[len(order) // 2], order[-1]
    stages = np.diff(frontier, axis=-1)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={'height_ratios': [1, 3]})
    title = folder.name.replace('p99_', 'P99 routing   /   BS ').replace('balanced_', 'Balanced   /   BS ')
    fig.suptitle(f'EP64    {title}', x=.075, y=.965, ha='left', fontsize=19, weight='bold')
    fig.legend([Patch(color=c) for c in COLORS], LABELS, loc='upper left', ncol=7,
               frameon=False, bbox_to_anchor=(.067, .924), fontsize=10)
    ax = axes[0]
    for y, index in enumerate([tail, typical]):
        for start, value, color in zip(frontier[index], stages[index], COLORS):
            ax.barh(y, value, left=start, height=.6, color=color)
        ax.text(elapsed[index], y, f'  {elapsed[index]:.1f} µs', va='center')
    ax.set_yticks([0, 1], ['Slowest', 'Median'])
    ax.set_xlim(0, elapsed.max() * 1.14)
    ax.set_title(f'Last core to reach each stage across 64 ranks    /    {len(order)} instrumented samples', loc='left')
    ax = axes[1]
    latest = stamps[tail].max(axis=1)
    for i, color in enumerate(COLORS):
        ax.barh(np.arange(64), latest[:, i + 1] - latest[:, i], left=latest[:, i], height=.88, color=color)
    ax.set_title('Slowest sample by rank', loc='left')
    ax.set_xlabel('Time from device release (µs)')
    ax.set_ylabel('Rank')
    ax.set_yticks([0, 8, 16, 24, 32, 40, 48, 56, 63])
    ax.set_ylim(64, -1)
    ax.set_xlim(0, elapsed.max() * 1.14)
    for plot in axes:
        plot.spines[['top', 'right', 'left']].set_visible(False)
        plot.tick_params(axis='y', length=0)
        plot.grid(axis='x', alpha=.15)
        plot.set_axisbelow(True)
    fig.subplots_adjust(left=.085, right=.955, top=.79, bottom=.09, hspace=.35)
    pdf.savefig(fig)
    plt.close(fig)
    active = counters[..., 2] > 0
    return dict(samples=len(order), typical_us=dict(zip(LABELS, stages[typical])),
                slowest_us=dict(zip(LABELS, stages[tail])), average_us=dict(zip(LABELS, stages.mean(0))),
                mean_active_aiv=active.sum(axis=2).mean(),
                max_activation_rows=int(counters[..., 2].max()),
                slowest_rank=int(latest[:, -1].argmax()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    report = {}
    with PdfPages(args.results / 'stages.pdf') as pdf:
        for case in sorted(args.results.glob('*/diagnostics.json'), key=lambda p: int(p.parent.name.split('_')[-1])):
            report[case.parent.name] = draw(case.parent, pdf)
    (args.results / 'stages.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
