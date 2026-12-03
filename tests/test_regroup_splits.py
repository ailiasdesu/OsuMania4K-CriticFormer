from collections import Counter
import pytest
from tools.regroup_splits import assign, audit, components


def test_transitive_links_do_not_cross_splits():
    rows = [
        dict(beatmapset_id=1, artist='A', title='B', split='train'),
        dict(beatmapset_id='1', artist='A remix', title='B', split='val'),
        dict(beatmapset_id=2, artist='A REMIX', title='Ｂ', split='test'),
        dict(beatmapset_id=3, split='train'),
        dict(beatmapset_id=4, split='test'),
    ]
    groups = components(rows)
    assert sorted(map(len, groups)) == [1, 1, 3]
    assert audit(rows, groups)['cross_split_groups'] == 1
    fixed = assign(rows, groups)
    assert assign(rows, groups) == fixed
    assert dict(Counter(r['split'] for r in fixed)) == {'train': 3, 'val': 1, 'test': 1}
    assert audit(fixed, groups)['cross_split_groups'] == 0
    assert rows[1]['split'] == 'val'
    reversed_rows = list(reversed(rows))
    assert list(reversed(assign(reversed_rows, components(reversed_rows)))) == fixed


def test_missing_identity_fails_closed():
    with pytest.raises(ValueError, match='no usable song identity'):
        components([{'title': 'not enough'}])
