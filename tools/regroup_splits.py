"""Audit and rebuild song-disjoint JSONL splits without touching source rows."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import ntpath
from pathlib import Path
import unicodedata


def norm(value):
    return ''.join(c for c in unicodedata.normalize('NFKC', str(value or '')).casefold()
                   if c.isalnum())


def identity_keys(row):
    for field in ('beatmapset_id', 'beatmap_id'):
        try:
            value = int(row.get(field) or 0)
        except (TypeError, ValueError):
            continue
        if value > 0:
            yield field, value
    artist, title = norm(row.get('artist')), norm(row.get('title'))
    if artist and title:
        yield 'song', (artist, title)
    audio = row.get('audio_path') or row.get('audio')
    if isinstance(audio, str) and audio.strip():
        yield 'audio', ntpath.normcase(ntpath.normpath(audio))


def components(rows):
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        keys = tuple(identity_keys(row))
        if not keys:
            raise ValueError(f'Row {i + 1} has no usable song identity; enrich the manifest first.')
        for key in keys:
            other = first.setdefault(key, i)
            parents[root(i)] = root(other)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    return list(groups.values())


def audit(rows, groups):
    crosses = defaultdict(set)
    for row in rows:
        for key in identity_keys(row):
            crosses[key].add(row.get('split', 'unset'))
    return {
        'rows': len(rows), 'groups': len(groups),
        'rows_by_split': dict(Counter(row.get('split', 'unset') for row in rows)),
        'cross_split_groups': sum(len({rows[i].get('split', 'unset') for i in g}) > 1 for g in groups),
        'cross_split_keys': dict(Counter(key[0] for key, val in crosses.items() if len(val) > 1)),
    }


def assign(rows, groups, val_ratio=.05, test_ratio=.05, seed=42):
    if not (0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio + test_ratio < 1):
        raise ValueError('Validation and test fractions must be positive and sum to less than one.')
    if len(groups) < 3:
        raise ValueError('Need at least three independent groups for three splits.')
    ratios = {'train': 1-val_ratio-test_ratio, 'val': val_ratio, 'test': test_ratio}
    targets = {s: n*len(rows) for s, n in ratios.items()}
    counts = Counter()
    out = [dict(row) for row in rows]

    def order(group):
        keys = {repr(key) for i in group for key in identity_keys(rows[i])}
        digest = hashlib.sha256((str(seed) + '|' + '|'.join(sorted(keys))).encode()).digest()
        return -len(group), digest

    ordered = sorted(groups, key=order)
    for j, group in enumerate(ordered):
        empty = [s for s in ratios if counts[s] == 0]
        eligible = empty if len(ordered)-j == len(empty) else ratios
        split = max(eligible, key=lambda s: targets[s] - counts[s])
        for i in group:
            out[i]['split'] = split
        counts[split] += len(group)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, help='New JSONL beside the input (never overwritten).')
    parser.add_argument('--val-ratio', type=float, default=.05)
    parser.add_argument('--test-ratio', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with args.manifest.open(encoding='utf-8-sig') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    groups = components(rows)
    print(json.dumps({'before': audit(rows, groups)}, ensure_ascii=False))
    if args.output:
        if args.output.resolve().parent != args.manifest.resolve().parent:
            parser.error('Output must be beside the input to preserve relative paths.')
        updated = assign(rows, groups, args.val_ratio, args.test_ratio, args.seed)
        after = audit(updated, groups)
        if after['cross_split_groups']:
            raise RuntimeError('Rebuilt splits overlap.')
        with args.output.open('x', encoding='utf-8') as f:
            for row in updated:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps({'after': after}, ensure_ascii=False))


if __name__ == '__main__':
    main()
