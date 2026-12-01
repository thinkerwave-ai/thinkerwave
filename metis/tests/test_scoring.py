import pytest

from metis.cases import Case
from metis.config import AgentConfig
from metis.scoring import (
    consistency,
    majority,
    normalise,
    summary,
    verdict,
)

TASK = "Classify support tickets into the right queue code."


def cfg(**kw):
    return AgentConfig(task=TASK, **kw)


def case(expected, cid="c1"):
    return Case(id=cid, input="x", expected=expected)


def test_exact_scorer_normalises():
    assert verdict("c7 ", case("C7"), cfg()) is True
    assert normalise("C 7") == "C 7"
    assert normalise("  C   7 ") == "C 7"


def test_exact_wrong():
    assert verdict("C8", case("C7"), cfg()) is False


def test_exact_integral_float_expected():
    assert verdict("3", case(3), cfg()) is True
    assert verdict("4", case(3), cfg()) is False


def test_escalate_is_none():
    assert verdict("escalate", case("C7"), cfg()) is None
    assert verdict("", case("C7"), cfg()) is None
    assert verdict("   ", case("C7"), cfg()) is None


def test_set_scorer_order_free():
    c = case(["a", "b"])
    assert verdict("B, a", c, cfg(scorer="set")) is True
    assert verdict('["b", "A"]', c, cfg(scorer="set")) is True
    assert verdict("a", c, cfg(scorer="set")) is False


def test_numeric_scorer():
    c = case(3.14)
    assert verdict("3.145", c, cfg(scorer="numeric:0.01")) is True
    assert verdict("3.2", c, cfg(scorer="numeric:0.01")) is False
    assert verdict("about three", c, cfg(scorer="numeric:0.01")) is False


def test_regex_scorer():
    assert verdict("Refund approved", case("x"), cfg(scorer=r"regex:^refund\b")) is True
    assert verdict("No", case("x"), cfg(scorer=r"regex:^refund\b")) is False


def test_untrusted_python_scorer_raises_trust_required():
    from metis.trust import TrustRequired

    with pytest.raises(TrustRequired):
        verdict("a", case("a"), cfg(scorer="python:mod:fn"))


def test_python_scorer_with_resolved_callable():
    assert verdict("A", case("a"), cfg(scorer="python:mod:fn"), lambda a, e: a.lower() == e) is True
    assert verdict("ESCALATE", case("a"), cfg(scorer="python:mod:fn"), lambda a, e: False) is None


def test_unknown_scorer():
    with pytest.raises(ValueError, match="fuzzy"):
        verdict("a", case("a"), cfg(scorer="fuzzy"))


def test_summary_values():
    s = summary([True, True, False, None])
    assert (s.right, s.wrong, s.escalated, s.n, s.net) == (2, 1, 1, 4, 1)
    assert round(s.precision, 3) == 0.667
    assert s.fitness == 0.625


def test_summary_no_answers():
    s = summary([None, None])
    assert s.precision == 0.0 and s.fitness == 0.5


def test_consistency():
    answers = [["A", "B"], ["A", "C"], ["A", "B"]]
    verdicts = [[True, True], [True, False], [True, True]]
    c = consistency(answers, verdicts, case_ids=["case1", "case2"])
    assert c.same_answer_rate == 0.5
    assert c.pass_k == 0.5
    assert c.flipping_ids == ["case2"]


def test_consistency_default_ids_and_case_insensitive():
    c = consistency([["A", "b"], ["a ", "B"]], [[True, True], [True, True]])
    assert c.same_answer_rate == 1.0 and c.flipping_ids == []


def test_majority_tie_is_escalated():
    assert majority([True, False, None]) is None
    assert majority([True, True, False]) is True
    assert majority([False, False, True]) is False
    assert majority([None, None, True]) is None


def test_validate_scorer_accepts_and_rejects():
    import pytest as _p

    from metis.scoring import validate_scorer

    for ok in ("exact", "set", "numeric", "numeric:0.5", "numeric:0", "regex:^a+$", "python:mod:fn"):
        validate_scorer(ok)
    for bad in ("numericfoo", "numeric:-1", "numeric:inf", "numeric:x", "regex:(", "python:nofn", "fuzzy"):
        with _p.raises(ValueError, match=bad.split(":")[0]):
            validate_scorer(bad)


def test_consistency_length_guard():
    import pytest as _p

    from metis.scoring import consistency

    with _p.raises(ValueError):
        consistency([["a", "b"], ["a"]], [[True, True], [True]])
    with _p.raises(ValueError):
        consistency([["a"]], [[True]], ["x", "y"])
