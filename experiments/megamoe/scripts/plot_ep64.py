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


# W2 input GET overlaps W1 FC2, and W1 RoCE return overlaps W2 compute.
WAVE_BOUNDARIES = [0, 1, 2, 3, 4, 5, 8, 10, 12, 43, 138, 140, 171, 144, 149, 145]
EARLY_BOUNDARIES = [0, 1, 2, 3, 4, 5, 8, 10, 12, 43, 47, 138, 140, 171, 175, 144, 149, 145]
# Source grouping has independent AIV0/AIV1 work. A frontier spans
# the last completion of the two roles, including their overlap.
SOURCE_BOUNDARIES = [0, 1, 2, 19, 147, 148, 144, 149, 150, 151]
COOPERATIVE_BOUNDARIES = [0, 1, 2, 19, 147, 148, 152, 153, 144, 149, 150, 151]
COOPERATIVE_LABELS = ['Pack', 'First PUT', 'FC1 W1 + gather', 'FC1 W2 + FC2 W1',
                      'Fold G1 + FC2 W2', 'Fold G2', 'Fold G3', 'Fold G0', 'Stripe wait',
                      'Final fold', 'CQ + readers']
SOURCE_LABELS = ['Pack', 'Input submit', 'FC1 W1 + gather', 'FC1 W2 + FC2 W1',
                 'Fold G0/G1', 'Fold G2/G3', 'Stripe wait', 'Final fold', 'CQ + readers']
SOURCE_COLORS = [COLORS[i] for i in (0, 1, 6, 7, 8, 9, 10, 11, 12)]
WAVE_LABELS = LABELS[:6] + ['FC1 W1', 'FC2 + GET W2', 'Fold W1', 'FC1 W2', 'FC2 W2', 'Fold W2'] + LABELS[-3:]
WAVE_COLORS = COLORS[:6] + COLORS[6:9] * 2 + COLORS[-3:]


def load_case(folder, boundaries):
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
                if (vectors[:, :, boundaries] <= 0).any():
                    raise ValueError(f'Missing AIV timestamps on rank {rank}')
                rows.append((vectors[:, :, boundaries] - archive['release'][:, None, None]) / archive['rate'])
                total = vectors[:, :, 18:21]
                if boundaries in (SOURCE_BOUNDARIES, COOPERATIVE_BOUNDARIES):
                    # AIV0 owns G0 and both activation passes. AIV1
                    # owns G1..G3 and may have a pack timestamp at 24.
                    total = np.zeros_like(vectors[:, :, :3])
                    total[:, 0::2, 0] = vectors[:, 0::2, 24]
                    total[:, 1::2, 0] = vectors[:, 1::2, 25:28].sum(-1)
                    total[:, 0::2, 1:] = vectors[:, 0::2, 28:30] + vectors[:, 0::2, 156:158]
                elif boundaries in (WAVE_BOUNDARIES, EARLY_BOUNDARIES):
                    total = total + vectors[:, :, 146:149]
                totals.append(total)
        stamps.append(np.concatenate(rows))
        counters.append(np.concatenate(totals))
    stamps = np.stack(stamps, axis=1)
    counters = np.stack(counters, axis=1)
    if not (counters[..., 0].sum(2) * 6 == counters[..., 2].sum(2)).all():
        raise ValueError('Mismatch between routed rows and H256 activation jobs')
    durations = np.concatenate([row['rank_max_us'] for row in reports['replay']])
    return stamps, counters, durations


def core_events(row, cube, host_fold, states):
    # Time values are ns from the release on this device. Each record holds
    # the interval end and an index into the shared activity dictionary.
    result = [int(row[0])]
    waves = host_fold and len(row) == 256
    interleaved = waves and not cube and bool(row[100])
    prefix = ""

    def until(slot, name, kind):
        end = int(row[slot])
        if end < result[-1]:
            raise ValueError(f'Non-monotonic or missing timestamp {slot} for {name}')
        state = states.setdefault((prefix + name, kind), len(states))
        result.extend((state, end))

    if waves and row[31]:
        if cube:
            for index in range(2):
                prefix = f'W{index + 1} '
                until(8, '等待启动', 'sync')
                for slot in range(32, 95, 3):
                    if not row[slot]:
                        break
                    until(slot, '等待源组与 FC1 计算', 'fc1')
                    until(slot + 1, '等待 AIV0 释放缓冲', 'pair')
                    until(slot + 2, 'FC1 与 FIX 写回', 'fc1')
                until(9, 'FC1 收尾', 'fc1')
                until(10, '回收双缓冲', 'pair')
                for slot in range(96, 128):
                    if not row[slot]:
                        break
                    until(slot, '等待 Hidden 与 FC2 分块计算', 'fc2')
                until(19, '发布 FC2 完成', 'control')
                row = row[128:]
        else:
            until(1, '打包输入与序号同步', 'route')
            until(2, '提前提交 RoCE 输入', 'transfer')
            activation = bool(row[3])
            for group in ([0] if activation else [1, 2, 3]):
                prefix = f'G{group} '
                event = 3 + 4 * group
                until(event, '等待分片与本机通知', 'wait')
                if group == 1 and row[20]:
                    until(20, '提交对端 G3 输入', 'transfer')
                until(event + 1, '扫描路由', 'route')
                until(event + 2, '直方图与行布局', 'route')
                until(event + 3, 'MXFP4 GET 与行号发布', 'transfer')
                if group == 0 and row[20]:
                    until(20, '提交对端 G2 输入', 'transfer')
            for index in range(2):
                prefix = f'W{index + 1} '
                if activation:
                    for slot in range(32, 95, 3):
                        if not row[slot]:
                            break
                        until(slot, '等待源组与激活准备', 'control')
                        until(slot + 1, '等待 Gate / Up', 'pair')
                        until(slot + 2, 'SwiGLU 与 H256 量化', 'activation')
                    until(19, '等待配对 AIC 回收', 'pair')
                else:
                    until(19, '规划回传' if not index else '等待 FC2 与本机通知',
                          'route' if not index else 'wait')
                if not index:
                    row = row[128:]
            prefix = ''
            if row[24]:
                until(20, '等待 W2 FC2 与本机通知' if activation else 'G1 归并与提交', 'wait' if activation else 'fold')
                until(24, 'G2 归并与提交', 'fold')
                until(25, 'G3 归并与提交', 'fold')
                until(16, 'G0 本地归并', 'fold')
            else:
                until(20, 'G0 本地归并' if activation else 'G1 归并与提交', 'fold')
                until(16, 'G2 归并与提交' if activation else 'G3 就绪与归并提交', 'fold')
            until(21, '等待本分片回传', 'wait')
            until(22, '最终归并', 'fold')
            until(23, 'CQ 回收与读者确认', 'wait')
        return result

    def next_dispatch():
        until(132, '下一波路由', 'route')
        until(157, '等待下一波直方图', 'sync')
        until(133, '下一波计数', 'route')
        until(134, '下一波 MXFP4 GET', 'transfer')
        until(135, '发布下一波行号', 'route')

    if not cube:
        until(22, '初始化', 'control')
        until(23, '等待序号同步', 'sync')
        until(24, '打包输入与路由', 'route')
        until(1, '等待打包完成', 'sync')
        receive = 45 if waves and row[45] else 2
        if row[25]:
            until(25, 'RoCE 发送输入', 'transfer')
            until(receive, '等待远端输入', 'wait')
        else:
            until(receive, '跳过输入发送', 'control')
        if receive == 45:
            until(46, '等待首批输入分片', 'sync')
            until(2, '提交第二批输入', 'transfer')
        until(26, '等待全部输入分片', 'sync')
        if row[27]:
            until(27, '通知本机输入就绪', 'transfer')
            until(28, '等待本机输入就绪', 'wait')
        else:
            until(28, '输入控制', 'control')
        until(3, '等待本机输入同步', 'sync')
        for start in (39, 41):
            if row[start]:
                until(start, '路由扫描', 'route')
                until(start + 1, '等待元数据 GET', 'wait')
        until(4, '扫描与整理路由', 'route')
        until(29, '等待直方图同步', 'sync')
        until(5, '合并专家计数', 'route')
        until(6, '拉取 MXFP4 行', 'transfer')
        until(30, '发布行号' if waves else '等待 GET 完成', 'route' if waves else 'wait')
        until(7, '结束分发' if waves else '复制重复命中', 'route')
        if interleaved:
            until(44, '等待第二批输入就绪', 'wait')
    for wave in range(2 if waves else 1):
        if waves:
            prefix = f'W{wave + 1} '
            if wave:
                row = row[128:]
        until(38, '准备计算', 'control')
        until(8, '等待 Dispatch 完成', 'sync')
        for slot in (*range(48, 99, 3), 125):
            if not row[slot]:
                break
            until(slot, 'FC1 计算与发射' if cube else '激活准备', 'fc1' if cube else 'control')
            until(slot + 1, '等待 AIV 释放缓冲' if cube else '等待 AIC 的 Gate / Up', 'pair')
            until(slot + 2, 'FC1 与 FIX 写回' if cube else 'SwiGLU 与 H256 量化', 'fc1' if cube else 'activation')
        if interleaved:
            if wave == 0 and row[132]:
                next_dispatch()
            if wave == 1 and row[41]:
                until(41, '准备第一波第三个对端', 'control')
                until(42, '与 FC1 并行的第一波第三个对端归并', 'fold')
        if cube:
            until(35, 'FC1 收尾', 'fc1')
            until(9, '等待配对 AIV 收尾', 'pair')
        else:
            until(9, '向量任务收尾', 'control')
        until(10, '等待 FC1 与量化同步', 'sync')
        if cube:
            for slot in range(100, 128):
                if not row[slot]:
                    break
                until(slot, 'FC2 分块计算', 'fc2')
            until(11, 'FC2 收尾', 'fc2')
        elif waves and wave == 0 and not interleaved:
            if row[44]:
                until(44, '等待第二批输入就绪', 'wait')
            next_dispatch()
            until(11, '分发收尾与回传规划', 'route')
        elif waves and row[39]:
            if row[109]:
                until(109, '提交第一波第三个对端 RoCE', 'transfer')
            until(39, '规划第二波回传', 'route')
            until(40, '与 FC2 并行的第一波本机归并', 'fold')
            until(11, '本机归并收尾', 'control')
        else:
            until(11, '规划回传', 'route')
        until(12, '等待 FC2 同步', 'sync')
        if waves and not cube:
            until(36, '准备本机同步', 'control')
            until(37, '等待本卡计算完成', 'sync')
            until(32, '等待同机 FC2 就绪', 'wait')
            until(13, '等待本机同步', 'sync')
            if interleaved or row[89]:
                for n in range(2 if interleaved and not wave else 3):
                    slot = (100 if interleaved else 89) + 3 * n
                    until(slot, f'对端 {n+1} 双缓冲加权与量化', 'fold')
                    until(slot + 1, f'等待对端 {n+1} 各分片', 'sync')
                    if row[33] and row[slot + 1] <= row[33] <= row[slot + 2]:
                        until(slot + 2, f'对端 {n+1} 提交 RoCE', 'transfer')
                    else:
                        until(slot + 2, '回传控制', 'control')
                until(43, '远端提交结束', 'control')
            else:
                until(34, '拉取 BF16 与主机聚合', 'fold')
                until(14, '等待本机聚合', 'sync')
                until(43, '提交 RoCE 回传', 'transfer')
            if row[47]:
                if wave or (not interleaved and not row[167]):
                    until(47, '回传期间本机聚合', 'fold')
                else:
                    until(47, '回传收尾', 'control')
    prefix = ""
    if not cube:
        if waves:
            until(15, '等待两波回传', 'wait')
        elif host_fold:
            until(36, '交换 BF16 专家行', 'transfer')
            until(37, '等待本卡发送完成', 'sync')
            until(32, '本机贡献就绪握手', 'wait')
            until(13, '等待本机全部贡献', 'sync')
            until(34, '主机聚合与 INT8 量化', 'fold')
        else:
            until(13, '逐卡归并与 PUT', 'fold')
            until(31, '发送完成通知', 'transfer')
            until(32, '等待本机返回行', 'wait')
        if not waves:
            until(14, '等待本机回传同步', 'sync')
            if row[33]:
                until(33, 'RoCE 回传', 'transfer')
                until(15, '等待远端回传', 'wait')
            else:
                until(15, '跳过回传发送', 'control')
        until(16, '等待全部回传分片', 'sync')
        until(21, '最终归并', 'fold')
    until(17, '计算结束' if cube else '回收 CQ 与收尾', 'control' if cube else 'wait')
    return result


def core_sample(folder, sample, host_fold):
    reports = json.loads((folder / 'diagnostics.json').read_text())
    replay, call = divmod(sample, len(reports['replay'][0]['rank_max_us']))
    states, ranks, packets = {}, [], []
    for rank in range(64):
        with np.load(folder / 'trace' / f'rank_{rank}' / f'{replay}.npz') as archive:
            stamps = archive['cycles'][call].astype(np.int64)
            if stamps.shape[1] == 24:
                return None
            if host_fold and stamps.shape[1] == 256:
                if stamps[0, 31]:
                    packets.append(int(stamps[1:56:2, 94:97].sum()))
                else:
                    packets.append(int(stamps[:56, [99, 227]].sum()))
            release = int(archive['release'][call])
            rows = np.where(stamps, np.rint((stamps - release) * (1000 / archive['rate'])), 0)
            tracks = [core_events(row, i >= 56, host_fold, states) for i, row in enumerate(rows)]
            ranks.append(tracks[56:] + tracks[:56])
    result = dict(states=list(states), ranks=ranks, replay=replay, call=call + reports['discarded_per_replay'])
    if any(packets):
        result['roce_return_rows'] = packets
    return result


def draw(folder, pdf, timelines, labels, host_fold):
    with np.load(folder / 'trace/rank_0/0.npz') as archive:
        waves = host_fold and archive['cycles'].shape[-1] == 256
        grouped = waves and bool(archive['cycles'][0, 0, 31])
        cooperative = grouped and bool(archive['cycles'][0, 0, 152])
        early = waves and bool(archive['cycles'][0, 0, 47])
        interleaved = waves and bool(archive['cycles'][0, 0, 100])
        local_with_fc2 = waves and bool(archive['cycles'][0, 0, 167])
    boundaries, colors = BOUNDARIES, COLORS
    if waves:
        boundaries, labels, colors = WAVE_BOUNDARIES, WAVE_LABELS, WAVE_COLORS
    if early:
        boundaries = EARLY_BOUNDARIES
        labels = ['Pack', 'Input W1', 'Ready', 'Route', 'Counts', 'GET W1', 'FC1 W1', 'FC2 + GET W2',
                  'Remote W1', 'Local W1', 'FC1 W2', 'FC2 W2', 'Remote W2', 'Local W2',
                  'RoCE wait', 'Final fold', 'CQ drain']
        if local_with_fc2:
            labels[9] = 'W1 drain'
            labels[11] = 'FC2 + Local W1'
        if interleaved:
            labels[6:11] = ['FC1 + GET W2', 'FC2 W1', 'Remote W1 ×2', 'W1 drain', 'FC1 + Fold W1']
        colors = COLORS[:6] + COLORS[6:10] * 2 + COLORS[-3:]
    if grouped:
        boundaries, labels, colors = SOURCE_BOUNDARIES, SOURCE_LABELS, SOURCE_COLORS
    if cooperative:
        boundaries, labels = COOPERATIVE_BOUNDARIES, COOPERATIVE_LABELS
        colors = SOURCE_COLORS[:5] + [COLORS[9], '#8f5e99', '#c38745'] + SOURCE_COLORS[-3:]
    stamps, counters, durations = load_case(folder, boundaries)
    frontier = stamps.max(axis=(1, 2))
    elapsed = frontier[:, -1]
    # Choose a single measured invocation. Independent per-rank medians
    # would destroy the ordering between the sending and receiving ranks.
    median = float(np.median(durations))
    typical = int(np.argmin(np.abs(durations - median)))
    tail = int(durations.argmax())
    latest = stamps[typical].max(axis=1)
    timelines[folder.name] = dict(p50=median, sample=typical, measured=float(durations[typical]),
                                   ranks=latest.round(3).tolist(), frontier=frontier[typical].round(3).tolist())
    timelines[folder.name].update(cores=core_sample(folder, typical, host_fold), labels=labels, colors=colors)
    stages = np.diff(frontier, axis=-1)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={'height_ratios': [1, 3]})
    title = folder.name.replace('p99_', 'P99 routing   /   BS ').replace('balanced_', 'Balanced   /   BS ')
    fig.suptitle(f'EP64    {title}', x=.075, y=.965, ha='left', fontsize=19, weight='bold')
    fig.legend([Patch(color=c) for c in colors], labels, loc='upper left', ncol=9 if early else 8 if waves else 7,
               frameon=False, bbox_to_anchor=(.067, .924), fontsize=10)
    ax = axes[0]
    for start, value, color in zip(frontier[typical], stages[typical], colors):
        ax.barh(0, value, left=start, height=.6, color=color)
    ax.text(elapsed[typical], 0, f'  {elapsed[typical]:.1f} µs', va='center')
    ax.set_yticks([0], ['P50 sample'])
    ax.set_xlim(0, elapsed[typical] * 1.14)
    ax.set_title(f'Last core to reach each stage across 64 ranks    /    {len(durations)} samples    /    P50 {median:.2f} µs', loc='left')
    ax = axes[1]
    for i, color in enumerate(colors):
        ax.barh(np.arange(64), latest[:, i + 1] - latest[:, i], left=latest[:, i], height=.88, color=color)
    ax.set_title(f'P50 sample by rank    /    call {typical + 1} · {durations[typical]:.2f} µs', loc='left')
    ax.set_xlabel('Time from device release (µs)')
    ax.set_ylabel('Rank')
    ax.set_yticks([0, 8, 16, 24, 32, 40, 48, 56, 63])
    ax.set_ylim(64, -1)
    ax.set_xlim(0, elapsed[typical] * 1.14)
    for plot in axes:
        plot.spines[['top', 'right', 'left']].set_visible(False)
        plot.tick_params(axis='y', length=0)
        plot.grid(axis='x', alpha=.15)
        plot.set_axisbelow(True)
    fig.subplots_adjust(left=.085, right=.955, top=.79, bottom=.09, hspace=.35)
    pdf.savefig(fig)
    plt.close(fig)
    active = counters[..., 2] > 0
    return dict(samples=len(durations), p50_us=median, sample_index=typical, sample_us=float(durations[typical]),
                typical_us=dict(zip(labels, stages[typical])), slowest_us=dict(zip(labels, stages[tail])),
                average_us=dict(zip(labels, stages.mean(0))),
                mean_active_aiv=active.sum(axis=2).mean(),
                max_activation_rows=int(counters[..., 2].max()),
                p50_last_rank=int(latest[:, -1].argmax()), slowest_rank=int(stamps[tail, :, :, -1].max(1).argmax()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    report, timelines = {}, {}
    manifest = args.results / 'manifest.json'
    host_fold = manifest.exists() and json.loads(manifest.read_text()).get('host_fold', False)
    with PdfPages(args.results / 'stages.pdf') as pdf:
        cases = args.results.glob('*/diagnostics.json')
        for case in sorted(cases, key=lambda p: (int(p.parent.name.split('_')[-1]), p.parent.name)):
            labels = LABELS.copy()
            use_host = host_fold and int(case.parent.name.split('_')[-1]) >= 448
            if use_host:
                labels[8:10] = ['Host exchange', 'Host fold']
            report[case.parent.name] = draw(case.parent, pdf, timelines, labels, use_host)
            timelines[case.parent.name].update(samples=report[case.parent.name]['samples'])
    template = Path(__file__).with_name('ep64_trace.html').read_text()
    payload = json.dumps(dict(colors=COLORS, cases=timelines), allow_nan=False, ensure_ascii=False, separators=(',', ':'))
    (args.results / 'timeline.json').write_text(payload)
    (args.results / 'stages.html').write_text(template.replace('__EP64_DATA__', payload))
    (args.results / 'stages.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
