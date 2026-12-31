"""Physical routing fixtures for EP64 with ten primary experts and one replica per rank."""

import numpy as np

from .ep64 import LOCAL, LOCAL_EXPERTS, TOPK, WORLD

SLOTS = LOCAL_EXPERTS + 1
PHYSICAL = SLOTS * WORLD
# Each rank hosts a copy of the next rank's first expert, wrapping at rank 63.
LOGICAL = (np.arange(WORLD)[:, None] * LOCAL_EXPERTS + np.arange(SLOTS)) % (WORLD * LOCAL_EXPERTS)

P99_LIMITS = {
    'peak_mean': (1.70 * .95, 1.70 * 1.05),
    'busiest_hot': (.514 * .95, .514 * 1.05),
    'top_slots': (.875 * .95, .875 * 1.05),
    'cv': (.25, .31),
    'busiest_top': (.88, .92),
    'hot_ranks': (.125, .25),
    'hot_share': (.37, .41),
    'busiest_group': (.29, .33),
    'remote': (.77, .81),
    'cross_group': (.175, .20),
}


def metrics(routes):
    if routes.ndim != 3 or routes.shape[0] != WORLD or routes.shape[2] != TOPK:
        raise ValueError('Expected routes [64, batch, 8]')
    if routes.min() < 0 or routes.max() >= PHYSICAL:
        raise ValueError('Physical expert ID out of bounds')
    if (np.diff(np.sort(LOGICAL.ravel()[routes], axis=-1), axis=-1) == 0).any():
        raise ValueError('A token selected the same logical expert twice')
    counts = np.bincount(routes.ravel(), minlength=PHYSICAL).reshape(WORLD, SLOTS)
    load = counts.sum(1)
    busy = int(load.argmax())
    hot = counts.max(1)
    owners = np.sort(routes // SLOTS, axis=-1)
    unique = np.ones_like(owners, dtype=bool)
    unique[..., 1:] = np.diff(owners, axis=-1) != 0
    src = np.arange(WORLD)[:, None, None]
    cross = unique & (owners // LOCAL != src // LOCAL)
    incoming = np.bincount(owners[cross] // LOCAL, minlength=WORLD // LOCAL)
    total = routes.size
    return dict(peak_mean=load.max() / load.mean(), busiest_hot=hot[busy] / load[busy],
                top_slots=np.sort(counts.ravel())[-round(PHYSICAL * .2):].sum() / total,
                cv=load.std() / load.mean(),
                busiest_top=np.sort(counts[busy])[-round(SLOTS * .2):].sum() / load[busy],
                hot_ranks=np.mean((hot * 2 >= load) & (load > 0)), hot_share=hot.sum() / total,
                busiest_group=load.reshape(-1, LOCAL).sum(1).max() / total,
                remote=np.count_nonzero(unique & (owners != src)) / total,
                cross_group=incoming.max() / total)


def _apportion(target, total):
    values = target * (total / target.sum())
    counts = np.floor(values).astype(int)
    counts[np.argsort(counts - values)[:total - counts.sum()]] += 1
    return counts


def _quotas(bs, rng):
    # Model the four hosts separately. Center the within-host variation so the
    # aggregate group shares survive rounding even for the smallest batches.
    spread = np.linspace(-.37, .37, LOCAL)
    loads = np.array([1.24, 1.04, .92, .80])[:, None] + spread
    loads[0] += np.linspace(-.09, .09, LOCAL)
    loads = rng.permuted(loads, axis=1).ravel()
    load = _apportion(loads, WORLD * bs * TOPK)
    order = np.argsort(-load, kind='stable')
    busy = order[0]
    triples = set(order[1:14])
    hot = set(rng.choice(order[14:], 11, replace=False))
    counts = np.empty((WORLD, SLOTS), dtype=int)
    for rank, rows in enumerate(load):
        if rank == busy:
            top = [.514, .386]
        elif rank in triples:
            top = [.333, .331, .329]
        elif rank in hot:
            top = [.515, .46]
        else:
            top = [.38, .37]
        slots = np.zeros(SLOTS, dtype=int)
        slots[:len(top)] = np.rint(np.array(top) * rows).astype(int)
        if bs <= 3:
            # Rounding these slots independently can spend more rows than
            # a rank owns, or turn a regular rank into a hot one.
            if rank == busy:
                slots[1] = round(rows * .90) - slots[0]
            elif rank in triples:
                slots[:3] = _apportion(np.array(top), rows)
            elif rank in hot:
                slots[1] = min(slots[1], rows - slots[0])
            else:
                slots[:2] = min(round(rows * .375), (rows - 1) // 2)
        slots[len(top):] = _apportion(rng.uniform(.5, 1.5, SLOTS - len(top)), rows - slots.sum())
        counts[rank] = rng.permutation(slots)
    return counts


def _remove_duplicates(rows, rng):
    # Swap complete slot IDs so the expert histogram is invariant. Checking both
    # rows also rules out primary/replica collisions on different ranks.
    logical = LOGICAL.ravel()[rows]
    bad = np.flatnonzero((np.diff(np.sort(logical, axis=1), axis=1) == 0).any(1))
    for token in bad:
        seen = set()
        for k, expert in enumerate(logical[token]):
            if expert in seen:
                for _ in range(100):
                    other = rng.integers(len(rows))
                    j = rng.integers(TOPK)
                    if expert not in logical[other] and logical[other, j] not in logical[token]:
                        rows[token, k], rows[other, j] = rows[other, j], rows[token, k]
                        logical[token, k], logical[other, j] = logical[other, j], expert
                        break
                else:
                    raise RuntimeError('Unable to repair duplicate logical expert')
            seen.add(logical[token, k])


def make_routes(bs, routing, seed):
    rng = np.random.default_rng(seed + bs)
    if routing == 'balanced':
        counts = np.tile((bs * TOPK + SLOTS - 1 - np.arange(SLOTS)) // SLOTS, (WORLD, 1))
        pairs = np.empty((0, 2), dtype=np.int32)
    elif routing == 'p99':
        counts = _quotas(bs, rng)
        # Correlate a fraction of expert choices within a rank to reproduce
        # deduplication. All remaining choices are drawn from the global pool.
        paired = []
        for rank, quota in enumerate(counts):
            first, second = np.argsort(-quota)[:2]
            size = round(quota.sum() * .185)
            quota[[first, second]] -= size
            paired.extend([[rank * SLOTS + first, rank * SLOTS + second]] * size)
        pairs = np.array(paired, dtype=np.int32)
    else:
        raise ValueError('Expected balanced or p99')
    singles = np.repeat(np.arange(PHYSICAL, dtype=np.int32), counts.ravel())
    rng.shuffle(singles)
    chunks = np.concatenate([pairs, singles.reshape(-1, 2)])
    rng.shuffle(chunks)
    rows = chunks.reshape(-1, TOPK)
    _remove_duplicates(rows, rng)
    rows = rng.permuted(rows, axis=1)
    rng.shuffle(rows, axis=0)
    routes = rows.reshape(WORLD, bs, TOPK)
    stats = metrics(routes)
    if routing == 'p99':
        for key, (low, high) in P99_LIMITS.items():
            # BS1 has 14 hits on the busiest rank. The nearest integer
            # to the 90% target is 13, outside the usual 88–92% interval.
            if bs == 1 and key == 'busiest_top' and stats[key] == 13 / 14:
                continue
            if not low <= stats[key] <= high:
                raise ValueError(f'BS{bs} {key}={stats[key]} outside [{low}, {high}]')
    return routes, stats
