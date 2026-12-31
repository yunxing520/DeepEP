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
MULTI_MAGIC = 0x45503634


def load_multi_case(folder, phases):
    reports = json.loads((folder / 'diagnostics.json').read_text())
    stamps, counters = [], []
    offsets = 16 + np.arange(phases) * 30
    for rank in range(64):
        rows, totals = [], []
        for replay in range(len(reports['replay'])):
            with np.load(folder / 'trace' / f'rank_{rank}' / f'{replay}.npz') as archive:
                raw = archive['cycles']
                vec, cube = raw[:, :56], raw[:, 56:]
                if not (vec[:, :, 9] == phases).all():
                    raise ValueError(f'Inconsistent wave count on rank {rank}')
                jobs = vec[:, :, offsets + 6].sum(-1)
                active = np.zeros_like(jobs)
                activated = np.zeros_like(jobs)
                active[:, ::2] = vec[:, ::2, offsets + 10].sum(-1)
                activated[:, ::2] = vec[:, ::2, offsets + 11].sum(-1)
                if (jobs.sum(1) * 6 != activated.sum(1)).any():
                    raise ValueError(f'Routed rows and activation jobs disagree on rank {rank}')
                totals.append(np.stack([jobs, active, activated], axis=-1))
                # The last FC2 per wave is a rank-wide milestone. Vector
                # updates are still concurrent and visible on each core.
                marks = np.concatenate([vec[:, :, :3].max(1), cube[:, :, offsets + 5].max(1),
                                        vec[:, :, 3:8].max(1)], axis=-1)
                if (marks <= 0).any():
                    raise ValueError(f'Missing boundary on rank {rank}')
                times = (marks - archive['release'][:, None]) / archive['rate']
                rows.append(np.maximum.accumulate(times, axis=-1)[:, None, :])
        stamps.append(np.concatenate(rows))
        counters.append(np.concatenate(totals))
    durations = np.concatenate([r['rank_max_us'] for r in reports['replay']])
    return np.stack(stamps, axis=1), np.stack(counters, axis=1), durations


def multi_events(row, core, phases, states, window_count):
    points = []

    def mark(slot, name, kind):
        if row[slot]:
            points.append((int(row[slot]), name, kind))

    def fold(start, label):
        mark(start, label + ' 规约准备', 'control')
        mark(start + 1, label + ' 路由与逆映射等待', 'route')
        mark(start + 2, label + ' 等待首批 FC2 行并读取', 'wait')
        mark(start + 3, label + ' 后续行读取、加权与量化', 'fold')

    cube = core >= 56
    if not cube:
        mark(1, '打包与发布', 'transfer')
        mark(2, '首批发送阶段结束', 'control')
        mark(42, '等待输入条带与发送队列', 'wait')
        mark(43, '提交输入 PUT', 'transfer')
    for phase in range(phases):
        base = 16 + phase * 30
        prefix = f'W{phase + 1} '
        if cube:
            mark(base, prefix + '准备启动', 'control')
            mark(base + 1, prefix + '等待 FC1 输入与调度', 'wait')
            mark(base + 2, prefix + 'FC1 与 FIX 写回', 'fc1')
            mark(base + 3, prefix + '回收双缓冲', 'pair')
            mark(base + 4, prefix + '等待激活与 FC2 调度', 'pair')
            for tile in range(24):
                mark(base + 6 + tile, prefix + f'FC2 发布块 {tile + 1}', 'fc2')
            mark(base + 5, prefix + 'FC2 收尾', 'fc2')
            continue
        if core % 2 or phase == 0:
            mark(base, prefix + '准备 GET', 'control')
            mark(base + 25, prefix + '等待 RoCE 输入提交', 'wait')
            mark(base + 1, prefix + '等待首批源数据', 'wait')
            mark(base + 2, prefix + '输入到齐与路由 GET', 'transfer')
            mark(base + 3, prefix + '专家直方图', 'route')
            mark(base + 28, prefix + '预取与等待直方图', 'sync')
            mark(base + 4, prefix + '行偏移与排布', 'route')
            mark(base + 29, prefix + 'MXFP4 搬运与逆映射', 'transfer')
            mark(base + 5, prefix + '发布输入就绪', 'sync')
        if core % 2 == 0:
            mark(base + 7, prefix + '发布映射与激活准备', 'control')
            mark(base + 8, prefix + '等待首个 Gate/Up', 'pair')
            mark(base + 9, prefix + 'SwiGLU、H256 与后续配对等待', 'activation')
        fold(base + 12, prefix)
        mark(base + 16, prefix + '等待首窗口规约完成', 'wait')
        for window in range(window_count):
            mark(base + 17 + window, prefix + f'窗口 {window + 1} 就绪并提交 PUT', 'transfer')
    if not cube:
        fold(12, '机内')
        mark(3, '进入最终汇总', 'control')
        if core % 2:
            for peer in range(3):
                mark(24 + peer, f'等待远端 {peer + 1} 首窗口', 'wait')
        mark(4, '等待回传及机内结果', 'wait')
        mark(5, '解码并写回', 'fold')
        mark(6, '回收发送队列', 'wait')
        mark(7, '释放机内读取权', 'sync')
    result = [int(row[0])]
    for end, name, kind in sorted(points, key=lambda x: x[0]):
        if end < result[-1]:
            raise ValueError(f'Invalid W{phases} timestamp for core {core} at {name}')
        if end > result[-1]:
            result.extend((states.setdefault((name, kind), len(states)), end))
    return result


def multi_transfers(stamps, times, rank, phases):
    host, lane = divmod(rank, 16)
    batch, width = map(int, stamps[0, 10:12])
    result = []
    starts = [16 + w * 30 for w in range(phases)]
    observers = [np.flatnonzero(stamps[1:56:2, start + 25]) * 2 + 1 for start in starts]
    first_owner = np.cumsum([0] + [len(group) for group in observers])
    if first_owner[-1] != 24:
        raise ValueError(f'Missing input observer for rank {rank}')
    for owner in range(24):
        worker = owner * 2 + 1
        stripe, peer = divmod(owner, 3)
        # Older captures have a zero mask and use the matching lane.
        peer_lane = lane ^ int(stamps[56 + stripe, 8])
        if not 0 <= peer_lane < 16:
            raise ValueError(f'Invalid gateway lane on stripe {stripe}')
        phase, = [w for w, start in enumerate(starts) if stamps[worker, start + 16]]
        start = starts[phase]
        observer = observers[phase][owner - first_owner[phase]]
        count = (stripe_tokens(batch, stripe) + width - 1) // width
        if width == 8:
            packed = int(stamps[worker, start + 11])
            rows = np.array([(packed >> (8 * w)) & 255 for w in range(count)])
        else:
            rows = stamps[worker, start + 21:start + 21 + count]
        if rows.sum() != stamps[worker, start + 7]:
            raise ValueError(f'Incorrect window sizes for rank {rank}, worker {worker}')
        for window, n in enumerate(rows):
            result.append(dict(rank=rank, worker=worker, peer=(host + peer + 1) % 4 * 16 + peer_lane,
                               segment=phase + 1, stripe=stripe, qp=stripe + 1, window=window,
                               input_put_ns=int(times[worker, 43]), input_observed_ns=int(times[observer, start + 25]),
                               return_bytes=int(n) * 4160, put_ns=int(times[worker, start + 17 + window]),
                               cq_ns=int(times[worker, 6])))
    # Every reader records when it has seen all commits needed for its
    # output. This is an upper bound on the observation for each peer.
    bounds = []
    for stripe in range(8):
        tokens = stripe_tokens(batch, stripe)
        values = []
        for start in range(0, tokens, width):
            readers = [stripe + i * 8 for i in range(7)
                       if i * tokens // 7 < start + width and (i + 1) * tokens // 7 > start]
            values.append([int(times[readers, 4].min())] * 3)
        bounds.append(values)
    return result, bounds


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
                    # AIV0 handles local rows and, with sliced inputs, the
                    # last remote group. Only activation rows count as work here.
                    total = np.zeros_like(vectors[:, :, :3])
                    total[:, 0::2, 0] = vectors[:, 0::2, 24]
                    if vectors[0, 0, 30]:
                        total[:, 0::2, 0] += vectors[:, 0::2, 27]
                    total[:, 1::2, 0] = vectors[:, 1::2, 25:28].sum(-1)
                    total[:, 0::2, 1:] = vectors[:, 0::2, 28:30] + vectors[:, 0::2, 156:158]
                    if vectors[0, 0, 30] and vectors[0, 0, 141]:
                        total[:, 0::2, 1:] += vectors[:, 0::2, 158:160]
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
    row_stream = not host_fold and bool(row[36])
    stripe_stream = row_stream and not cube and bool(row[37])
    source_stream = stripe_stream and bool(row[44])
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
            phases = 3 if row[139] else 2
            for index in range(phases):
                prefix = f'W{index + 1} '
                until(12 if index == 2 else 8, '等待启动', 'sync')
                split = phases == 3 and index > 0
                first = 62 if index == 2 else 32
                for slot in range(first, first + 30 if split else 95, 3):
                    if not row[slot]:
                        break
                    until(slot, '等待源组与 FC1 计算', 'fc1')
                    until(slot + 1, '等待 AIV0 释放缓冲', 'pair')
                    until(slot + 2, 'FC1 与 FIX 写回', 'fc1')
                until(13 if index == 2 else 9, 'FC1 收尾', 'fc1')
                until(14 if index == 2 else 10, '回收双缓冲', 'pair')
                first = 112 if index == 2 else 96
                for slot in range(first, first + 16 if split else 128):
                    if not row[slot]:
                        break
                    until(slot, '等待 Hidden 与 FC2 分块计算', 'fc2')
                until(11 if split and index == 1 else 19, '发布 FC2 完成', 'control')
                if not index:
                    row = row[128:]
        else:
            until(1, '打包输入与序号同步', 'route')
            sliced = bool(row[30])
            row_ready = sliced and bool(row[145])
            late_submit = sliced and row[96] > row[2]
            if sliced and row[96] and not late_submit:
                until(96, '等首批输入分片', 'wait')
                until(97, '提交输入分片', 'transfer')
            activation = bool(row[3])
            stream = sliced and not activation and bool(row[40])

            def stream_events(limit):
                for stripe in range(8):
                    stamp = row[32 + stripe]
                    if result[-1] < stamp <= limit:
                        until(32 + stripe, f'提交输入片 {stripe}', 'transfer')

            if stream:
                stream_events(row[2])
            until(2, '提交输入后准备' if sliced else '提前提交 RoCE 输入', 'control' if sliced else 'transfer')

            def gather(group):
                nonlocal prefix
                prefix = (f'分段 {group} ' if sliced else f'G{group} ')
                event = 3 + 4 * group
                detail = 100 + 5 * group
                if sliced and row[detail]:
                    until(detail, '等待 RoCE 分片', 'wait')
                    until(event, '机内通知', 'transfer')
                else:
                    until(event, '等待分片与本机通知', 'wait')
                if sliced:
                    if row_ready and group and row[20 + group]:
                        until(20 + group, '等待首个机内分片', 'wait')
                        until(detail + 1, '按就绪分片读取 ID 与等待余片', 'transfer')
                    else:
                        until(detail + 1, '等待机内就绪与发起 ID 读取', 'wait')
                    until(detail + 2, '等待读取 ID', 'transfer')
                elif group == 1 and row[20]:
                    until(20, '提交对端 G3 输入', 'transfer')
                until(event + 1, '扫描路由与写直方图' if sliced else '扫描路由', 'route')
                if sliced:
                    until(detail + 3, '等待直方图', 'sync')
                until(event + 2, '直方图与行布局', 'route')
                if sliced:
                    until(detail + 4, 'MXFP4 GET 与逆映射写回', 'transfer')
                    until(event + 3, '收集完成通知', 'sync')
                else:
                    until(event + 3, 'MXFP4 GET 与行号发布', 'transfer')
                    if group == 0 and row[20]:
                        until(20, '提交对端 G2 输入', 'transfer')

            if activation:
                gather(0)
            else:
                gather(1)
                if late_submit:
                    until(96, '准备尾批输入', 'control')
                    until(97, '提交尾批输入分片', 'transfer')
                if stream:
                    stream_events(row[145])
                if row_ready:
                    until(145, '首波逆映射发布', 'control')
                gather(2)
                if not sliced or row[15]:
                    gather(3)
            phases = 3 if sliced and activation and row[141] else 2
            first_page = row
            last_get = 1 if phases == 3 and row[15] > row[141] else 0
            for index in range(phases):
                prefix = f'W{index + 1} '
                if activation:
                    if row_ready and index:
                        until(16 + index, '逆映射发布', 'control')
                    split = phases == 3 and index > 0
                    first = 62 if index == 2 else 32
                    for slot in range(first, first + 30 if split else 95, 3):
                        if not row[slot]:
                            break
                        until(slot, '等待源组与激活准备', 'control')
                        until(slot + 1, '等待 Gate / Up', 'pair')
                        until(slot + 2, 'SwiGLU 与 H256 量化', 'activation')
                    if split and index == 1:
                        until(13, '等待配对 AIC 回收', 'pair')
                        if not row_ready:
                            until(14, '等待 W2 FC2 与本机通知', 'wait')
                    else:
                        until(19, '等待配对 AIC 回收', 'pair')
                else:
                    if row_ready and index:
                        until(19, '切换至按行归并', 'control')
                    else:
                        until(19, '规划回传' if not index else '等待 FC2 与本机通知',
                              'route' if not index else 'wait')
                if sliced and activation and first_page[15] and index == last_get:
                    row = first_page
                    gather(3)
                row = first_page[128:]
            prefix = ''
            if sliced:
                if activation:
                    phase = '分段 2' if row[26] else f'W{phases}'
                    if row_ready:
                        until(20, '切换至按行归并', 'control')
                    else:
                        until(20, f'等待 {phase} FC2 与本机通知', 'wait')

                def fold_detail(group):
                    detail = 1 + 3 * group
                    if row[detail]:
                        until(detail, '读取归并计划和槽位', 'route')
                        if row[detail + 1]:
                            until(detail + 1, '首块路由与逆映射等待' if row_ready else '首块路由与等待所需 FC2 行', 'wait')
                        if row[96 + group] and row[124 + group]:
                            until(96 + group, '读取逆映射', 'transfer')
                            until(124 + group, '首批 FC2 行就绪检查及 BF16 拉取' if row_ready else '首批 BF16 行读取与系数准备', 'transfer')
                            until(detail + 2, '加权与 INT8 编码、后续行读取及写回', 'fold')
                        else:
                            until(detail + 2, '读取映射、拉取 BF16、加权与 INT8 编码', 'fold')

                for group, slot in ((1, 20), (2, 24), (3, 25)):
                    if activation and (group == 1 or (group == 2 and phases == 3)):
                        continue
                    if group == 2 and row[27] and not activation:
                        prefix = '本机 '
                        fold_detail(0)
                        until(27, '发布本机部分结果', 'fold')
                    prefix = f'分段 {group} '
                    if activation and group == 3 and row[26]:
                        until(26, '等待 FC2 与本机通知', 'wait')
                    fold_detail(group)
                    if row[100 + group * 2]:
                        until(100 + group * 2, '归并与等待其他生产者', 'fold')
                        if row[32] and not activation:
                            for window in range(8):
                                if not row[32 + window]:
                                    break
                                until(48 + window, f'等待回传块 {window}', 'wait')
                                until(32 + window, f'提交回传块 {window}', 'transfer')
                        until(101 + group * 2, '回传 PUT 提交完成', 'transfer')
                    until(slot, '归并与发布', 'fold')
                if activation or not row[27]:
                    prefix = '本机 '
                    fold_detail(0)
                prefix = ''
                until(16, '归并收尾' if row[27] else '本机归并', 'fold')
                for g in (1, 2, 3):
                    until(110 + g, f'等待远端 G{g} 回传', 'wait')
            elif row[24]:
                until(20, '等待 W2 FC2 与本机通知' if activation else 'G1 归并与提交', 'wait' if activation else 'fold')
                until(24, 'G2 归并与提交', 'fold')
                until(25, 'G3 归并与提交', 'fold')
                until(16, 'G0 本地归并', 'fold')
            else:
                until(20, 'G0 本地归并' if activation else 'G1 归并与提交', 'fold')
                until(16, 'G2 归并与提交' if activation else 'G3 就绪与归并提交', 'fold')
            until(21, '等待本分片回传', 'wait')
            until(22, '最终归并', 'fold')
            if sliced:
                until(114, '回收发送 CQ', 'wait')
            until(23, '读者确认' if sliced else 'CQ 回收与读者确认', 'wait')
        return result

    def next_dispatch():
        until(132, '下一波路由', 'route')
        until(157, '等待下一波直方图', 'sync')
        until(133, '下一波计数', 'route')
        until(134, '下一波 MXFP4 GET', 'transfer')
        until(135, '发布下一波行号', 'route')

    if not cube:
        until(22, '初始化', 'control')
        until(23, '发布本核序号' if stripe_stream else '等待序号同步', 'control' if stripe_stream else 'sync')
        until(24, '打包输入与路由', 'route')
        until(1, '等待打包完成', 'sync')
        receive = 45 if waves and row[45] else 2
        if row[25]:
            until(25, 'RoCE 发送输入', 'transfer')
            until(receive, '完成输入提交' if source_stream else '等待远端输入', 'control' if source_stream else 'wait')
        else:
            until(receive, '跳过输入发送', 'control')
        if receive == 45:
            until(46, '等待首批输入分片', 'sync')
            until(2, '提交第二批输入', 'transfer')
        until(26, '等待本核源分片与发布通知' if source_stream else '等待全部输入分片', 'wait' if source_stream else 'sync')
        if row[27]:
            until(27, '通知本机输入就绪', 'transfer')
            until(28, '完成输入通知' if stripe_stream else '等待本机输入就绪', 'control' if stripe_stream else 'wait')
        else:
            until(28, '输入控制', 'control')
        until(3, '准备读取源数据' if stripe_stream else '等待本机输入同步', 'control' if stripe_stream else 'sync')
        for start in (39, 41):
            if row[start]:
                if stripe_stream and start == 39:
                    until(start, '等待本核源数据与发起元数据 GET', 'wait')
                else:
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
        if row_stream:
            until(10, '切换到按行消费', 'control')
        else:
            until(10, '等待 FC1 与量化同步', 'sync')
        if cube:
            for slot in range(100, 128):
                if not row[slot]:
                    break
                until(slot, '等待 Hidden 与 FC2 分块计算' if row_stream else 'FC2 分块计算', 'fc2')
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
        if row_stream:
            until(12, '切换到回传', 'control')
        else:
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
            until(13, '等待 FC2 行、归并与 PUT' if row_stream else '逐卡归并与 PUT', 'fold')
            until(31, '发送完成通知', 'transfer')
            until(32, '等待本机返回行', 'wait')
        if not waves:
            until(14, '切换到回传队列' if stripe_stream else '等待本机回传同步', 'control' if stripe_stream else 'sync')
            if row[33]:
                until(33, 'RoCE 回传', 'transfer')
                until(15, '等待远端回传', 'wait')
            else:
                until(15, '跳过回传发送', 'control')
        until(16, '等待所需回传分片' if stripe_stream else '等待全部回传分片', 'wait' if stripe_stream else 'sync')
        until(21, '最终归并', 'fold')
    until(17, '计算结束' if cube else '回收 CQ 与收尾', 'control' if cube else 'wait')
    return result


def stripe_tokens(batch, stripe):
    return (stripe + 1) * batch // 8 - stripe * batch // 8


def sliced_transfers(stamps, times, rank):
    """Join sender and receiver by absolute peer and QP, without comparing device clocks."""
    host, lane = divmod(rank, 16)
    transfers = []
    rows = int(stamps[0, 98])
    batch = int(stamps[0, 99])
    positions = [0] * 4
    observers = [np.flatnonzero(stamps[:56, 120 + g]) for g in range(4)]
    for owner in range(24):
        worker = 2 * owner + 1
        stripe, peer = divmod(owner, 3)
        windows = (stripe_tokens(batch, stripe) + rows - 1) // rows if rows else 1
        dest = (host + peer + 1) % 4
        source_rank = dest * 16 + lane
        row = times[worker]
        groups = [g for g in (1, 2, 3) if row[229 + 2 * g]]
        if len(groups) != 1:
            raise ValueError(f'Expected one return from rank {rank} worker {worker}')
        group = groups[0]
        # The gather observer on this rank handles the opposite direction
        # of this QP. Its event includes any earlier commit checks.
        even_reader = group == 3 and bool(stamps[0, 15])
        observer = int(observers[group][positions[group]]) if len(observers[group]) else (
            2 * positions[group] + int(not even_reader))
        positions[group] += 1
        planner = worker - int(even_reader)
        input_queues = int(stamps[worker, 40])
        if input_queues:
            sender = 2 * (stripe % input_queues * 3 + peer) + 1
            input_put = times[sender, 32 + stripe]
        else:
            sender, input_queues = worker, 8
            input_put = row[97]
        total = int(stamps[planner, 124 + group])
        counts = stamps[worker, 168:168 + windows] if rows else [total]
        if sum(counts) != total:
            raise ValueError(f'Packet count mismatch on rank {rank}, stripe {stripe}, peer {source_rank}')
        for window, count in enumerate(counts):
            transfers.append(dict(epoch=int(stamps[worker, 30]), rank=rank, worker=worker,
                                  peer=source_rank, segment=group, stripe=stripe, qp=stripe + 1,
                                  window=window, input_put_ns=int(input_put),
                                  input_worker=sender, input_qp=stripe % input_queues + 1,
                                  input_observed_ns=int(times[observer, 120 + group]),
                                  return_bytes=int(count) * 4160,
                                  encoded_ns=int(row[176 + window] if rows else row[228 + 2 * group]),
                                  put_ns=int(row[160 + window] if rows else row[229 + 2 * group]),
                                  cq_ns=int(row[242])))
    return transfers


def observed_returns(stamps, times):
    """Earliest receiver observation per stripe, token window and relative source."""
    rows = int(stamps[0, 98])
    if not rows:
        return times[:56, 239:242].reshape(7, 8, 1, 3).min(0).astype(int).tolist()
    arrivals = []
    for stripe in range(8):
        width = stripe_tokens(int(stamps[0, 99]), stripe)
        observed = np.full(((width + rows - 1) // rows, 3), np.inf)
        for reader in range(7):
            first = (reader * width // 7) // rows
            last = ((reader + 1) * width // 7 - 1) // rows
            for window in range(first, last + 1):
                index = 243 + 3 * (window - first)
                stamps_ns = times[reader * 8 + stripe, index:index + 3]
                observed[window] = np.minimum(stamps_ns, observed[window])
        if not np.isfinite(observed).all() or (observed <= 0).any():
            raise ValueError('Missing ordered return commit')
        arrivals.append(observed.astype(int).tolist())
    return arrivals


def transfer_progress(transfers, arrivals):
    posts = {(t['rank'], t['peer'], t['stripe']): t['input_put_ns'] for t in transfers if not t['window']}
    for item in transfers:
        other, lane = divmod(item['peer'], 16)
        relative = (item['rank'] // 16 - other) % 4
        item['peer_input_put_ns'] = posts[item['peer'], item['rank'], item['stripe']]
        item['receive_ns'] = arrivals[other * 16 + lane][item['stripe']][item['window']][relative - 1]
    by_host = [sum(t['return_bytes'] for t in transfers if t['rank'] // 16 == h) for h in range(4)]
    busiest = int(np.argmax(by_host))
    report = dict(bytes_by_host=by_host, busiest_host=busiest)
    report['last_input_observed_ns'] = [
        max(t['input_observed_ns'] for t in transfers if t['segment'] == group)
        for group in sorted({item['segment'] for item in transfers})
    ]
    for key, items in [('global', transfers), ('busiest', [t for t in transfers if t['rank'] // 16 == busiest])]:
        total = sum(t['return_bytes'] for t in items)
        report[key] = {}
        for field in ('put_ns', 'receive_ns', 'cq_ns'):
            report[key][field] = {
                str(us): sum(t['return_bytes'] for t in items if t[field] <= us * 1000) / total if total else 1.0
                for us in (375, 425, 450, 475, 500)
            }
    return report


def core_sample(folder, sample, host_fold):
    reports = json.loads((folder / 'diagnostics.json').read_text())
    replay, call = divmod(sample, len(reports['replay'][0]['rank_max_us']))
    states, ranks, packets = {}, [], []
    transfers, arrivals = [], []
    for rank in range(64):
        with np.load(folder / 'trace' / f'rank_{rank}' / f'{replay}.npz') as archive:
            stamps = archive['cycles'][call].astype(np.int64)
            if stamps.shape[1] == 24:
                return None
            multi = host_fold and stamps[0, 8] == MULTI_MAGIC
            release = int(archive['release'][call])
            rows = np.where(stamps, np.rint((stamps - release) * (1000 / archive['rate'])), 0)
            if multi:
                phases = int(stamps[0, 9])
                sends, bounds = multi_transfers(stamps, rows, rank, phases)
                transfers.extend(sends)
                arrivals.append(bounds)
                packets.append(sum(item['return_bytes'] for item in sends) // 4160)
                windows = 64 // int(stamps[0, 11])
                tracks = [multi_events(row, i, phases, states, windows) for i, row in enumerate(rows)]
                ranks.append(tracks[56:] + tracks[:56])
                continue
            if host_fold and stamps.shape[1] == 256:
                if stamps[0, 30] and stamps[0, 31]:
                    packets.append(int(stamps[:56, 125:128].sum()))
                elif stamps[0, 31]:
                    packets.append(int(stamps[1:56:2, 94:97].sum()))
                else:
                    packets.append(int(stamps[:56, [99, 227]].sum()))
            if (host_fold and stamps.shape[1] == 256 and stamps[0, 31] and stamps[0, 30]):
                transfers.extend(sliced_transfers(stamps, rows, rank))
                # Multiple AIVs decode the same stripe. Use the first observation
                # of the ordered commit, which can lag the actual arrival.
                arrivals.append(observed_returns(stamps, rows))
            tracks = [core_events(row, i >= 56, host_fold, states) for i, row in enumerate(rows)]
            ranks.append(tracks[56:] + tracks[:56])
    result = dict(states=list(states), ranks=ranks, replay=replay, call=call + reports['discarded_per_replay'])
    if transfers:
        result['progress'] = transfer_progress(transfers, arrivals)
        if multi:
            result['progress']['receive_upper_bound'] = True
            result['waves'] = phases
        result['transfers'] = transfers
    if any(packets):
        result['roce_return_rows'] = packets
    return result


def draw(folder, pdf, timelines, labels, host_fold):
    with np.load(folder / 'trace/rank_0/0.npz') as archive:
        waves = host_fold and archive['cycles'].shape[-1] == 256
        multi = waves and archive['cycles'][0, 0, 8] == MULTI_MAGIC
        if multi:
            phases = int(archive['cycles'][0, 0, 9])
        grouped = waves and not multi and bool(archive['cycles'][0, 0, 31])
        sliced = grouped and bool(archive['cycles'][0, 0, 30])
        cooperative = grouped and bool(archive['cycles'][0, 0, 152])
        three_phases = sliced and bool(archive['cycles'][0, 0, 141])
        early = waves and not multi and bool(archive['cycles'][0, 0, 47])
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
    if sliced:
        labels = ['Pack', 'Input window', 'FC1 W1 + GET', 'W2 activation + GET', 'First fold + W2 FC2',
                  'Remote fold 2', 'Remote fold 3', 'Local fold', 'Return wait', 'Decode', 'CQ + readers']
    if three_phases:
        labels[3:6] = ['W2/W3 activation + GET', 'First fold + W3 FC2', 'Remote fold 2']
    if multi:
        labels = ['Pack', 'Input window'] + [f'W{w + 1} FC2' for w in range(phases)]
        labels.extend(['Remaining fold', 'Return wait', 'Decode', 'CQ', 'Readers'])
        colors = COLORS[:2] + [COLORS[6 + w % 2] for w in range(phases)] + COLORS[8:13]
        stamps, counters, durations = load_multi_case(folder, phases)
    else:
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
    if sliced or multi:
        # Use whole invocations across all 64 ranks for each latency percentile.
        tail99 = int(np.argmin(np.abs(durations - np.percentile(durations, 99))))
        for label, index in [('P99', tail99), ('max', tail)]:
            timelines[folder.name + '_' + label] = dict(
                p50=median, sample=index, measured=float(durations[index]), selection=label, samples=len(durations),
                ranks=stamps[index].max(axis=1).round(3).tolist(), frontier=frontier[index].round(3).tolist(),
                cores=core_sample(folder, index, host_fold), labels=labels, colors=colors)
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
    slow = np.argsort(durations)[-max(1, int(np.ceil(len(durations) * .05))):]
    fast = np.ones(len(durations), dtype=bool)
    fast[slow] = False
    return dict(samples=len(durations), p50_us=median, sample_index=typical, sample_us=float(durations[typical]),
                slowest_five_percent_us=dict(zip(labels, stages[slow].mean(0))),
                remaining_us=dict(zip(labels, stages[fast].mean(0))) if fast.any() else {},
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
    config = json.loads(manifest.read_text()) if manifest.exists() else {}
    host_fold = config.get('host_fold', False)
    with PdfPages(args.results / 'stages.pdf') as pdf:
        cases = args.results.glob('*/diagnostics.json')
        for case in sorted(cases, key=lambda p: (int(p.parent.name.split('_')[-1]), p.parent.name)):
            labels = LABELS.copy()
            use_host = host_fold and int(case.parent.name.split('_')[-1]) >= config.get('min_fold_batch', 448)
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
