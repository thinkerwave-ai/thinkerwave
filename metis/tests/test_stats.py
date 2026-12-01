from metis.stats import mcnemar_wrong, paired_bootstrap_net, proven


def test_mcnemar_known():
    assert mcnemar_wrong([True] * 10, [False] * 10) == 0.001953125


def test_mcnemar_no_discordance():
    assert mcnemar_wrong([True, False], [True, False]) == 1.0


def test_bootstrap_excludes_zero():
    delta, lo, hi = paired_bootstrap_net([-1] * 50, [1] * 50)
    assert delta == 2 and lo > 0 and hi >= lo


def test_bootstrap_deterministic():
    a = paired_bootstrap_net([1, 0, -1, 1], [1, 1, 0, -1], n=500)
    assert a == paired_bootstrap_net([1, 0, -1, 1], [1, 1, 0, -1], n=500)


def test_proven_flags_independent():
    base = [0] * 30 + [-1] + [1] * 19
    new = [1] * 30 + [1] + [1] * 19
    p = proven(base, new)
    assert p.improvement is True
    assert p.fewer_wrong is False
    assert p.p_wrong == 1.0
    assert p.ci[0] > 0


def test_proven_fewer_wrong():
    p = proven([-1] * 12, [1] * 12)
    assert p.improvement and p.fewer_wrong


def test_mcnemar_midrange_and_cap():
    # b=2 (base wrong, new right), c=8: two-sided exact p = 2 * P(X<=2 | n=10) = 0.109375
    base = [True] * 2 + [False] * 8
    new = [False] * 2 + [True] * 8
    assert mcnemar_wrong(base, new) == 0.109375
    assert mcnemar_wrong([True] * 5 + [False] * 5, [False] * 5 + [True] * 5) == 1.0  # b == c


def test_proven_fewer_wrong_false_when_new_is_worse():
    base = [1] * 20
    new = [-1] * 12 + [1] * 8
    p = proven(base, new)
    assert p.p_wrong < 0.05 and p.fewer_wrong is False
