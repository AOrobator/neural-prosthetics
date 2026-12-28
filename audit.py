"""Recount saved grades with Python's standard library."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL = dict(solver=399, pruned_base=46, pruned_wsp=399, pruned_shuffle=47,
            intact_base=122, intact_wsp=399, intact_shuffle=112,
            plain=399, plain_shuffle=68, reason=363, reason_plain=395)
ROUTES = dict(compass=129, compass_shuffle=0)


def load():
    with (ROOT / 'cases.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def check(rows):
    ids = [r['id'] for r in rows]
    if sorted(ids) != [f'em_conf_{i:03}' for i in range(400)]:
        raise ValueError('Missing, extra or duplicate case')
    counts = Counter((r['task'], r['reachable']) for r in rows)
    expected = {('reachable_set', ''): 100, ('move_endpoint', ''): 100}
    for task in ('optimal_route', 'reroute_after_blockage'):
        expected.update({(task, '1'): 67, (task, '0'): 33})
    if counts != expected:
        raise ValueError('Task or reachability mismatch')
    for r in rows:
        for arm in [*FULL, *ROUTES]:
            present = arm in FULL or r['reachable'] != ''
            if r[arm] not in (('0', '1') if present else ('',)):
                raise ValueError((r['id'], arm))
        for arm in ROUTES:
            if r['reachable'] == '1' and r[arm] == '1':
                if r[arm+'_valid'] != '1' or int(r[arm+'_moves']) != int(r['distance']):
                    raise ValueError(('Inconsistent successful route', r['id'], arm))
    for arm, target in {**FULL, **ROUTES}.items():
        subset = rows if arm in FULL else [r for r in rows if r['reachable'] == '1']
        if sum(int(r[arm]) for r in subset) != target:
            raise ValueError(f'Score mismatch for {arm}')
    for arm in ('solver', 'pruned_wsp', 'intact_wsp', 'plain'):
        if [r['id'] for r in rows if r[arm] == '0'] != ['em_conf_309']:
            raise ValueError(f'Unexpected miss for {arm}')


if __name__ == '__main__':
    rows = load()
    check(rows)
    if hashlib.sha256((ROOT/'cases.csv').read_bytes()).hexdigest() != (
            '20008bd4e71bf7ff049a4d89f024c07b9da4fe5e5d7ca2743b98d4e377618ef0'):
        raise ValueError('Changed cases.csv')
    print('arm                 all cases   reachable   unreachable')
    for arm in [*FULL, *ROUTES]:
        def tally(group):
            values = [int(r[arm]) for r in rows if r[arm] and
                      (group is None or r['reachable'] == group)]
            return f'{sum(values)}/{len(values)}'
        print(f'{arm:20}{tally(None):12}{tally("1"):12}{tally("0")}')
    print('Shared solver, WSP and direct plaintext miss: em_conf_309')
    print('Reachable Compass misses:', *(r['id'] for r in rows
          if r['reachable'] == '1' and r['compass'] == '0'))
