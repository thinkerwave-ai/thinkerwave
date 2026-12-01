
from metis.cases import Case
from metis.config import AgentConfig
from metis.prices import PRICES, cost_usd
from metis.providers import ModelReply
from metis.scoring import verdict
from metis.wrapper import FIXED_SUFFIX, FREE_SUFFIX, build_user_message, parse_answer

CFG = AgentConfig(task="Classify support tickets by urgency level.")
CASE = Case(id="a", input="ticket text", expected="high")


def test_suffix_exact_copy():
    assert build_user_message(CASE, "free") == "ticket text" + FREE_SUFFIX
    assert FREE_SUFFIX == (
        "\n\nWork in whatever way your instructions call for. End your reply with ONE final line of JSON only: "
        '{"answer": "<answer>", "reasoning": "<one line>"}. If your rules do not single out one answer, answer "ESCALATE".'
    )
    assert build_user_message(CASE, "fixed").endswith(FIXED_SUFFIX)
    assert FIXED_SUFFIX == (
        '\n\nReply with JSON only: {"answer": "<answer>", "reasoning": "<two or three lines>"}. '
        'If your rules do not single out one answer, answer "ESCALATE".'
    )


def test_dict_input_serialised():
    msg = build_user_message(Case(id="b", input={"k": 1}, expected="x"), "free")
    assert msg.startswith('{"k": 1}')


def test_parse_last_json_line():
    text = 'first {"answer": "low", "reasoning": "x"}\nthen\n{"answer": "high", "reasoning": "because"}'
    assert parse_answer(text) == ("high", "because", "ok")


def test_parse_ignores_json_without_answer_and_nested():
    text = '{"answer": "A", "reasoning": "r"}\n{"other": 1}'
    assert parse_answer(text)[0] == "A"


def test_unparsed_reply_is_escalated_and_flagged():
    answer, _, status = parse_answer("I think it is probably high urgency.")
    assert status == "unparsed"
    assert verdict(answer, CASE, CFG) is None


def test_cost_none_without_usage():
    r = ModelReply(text="", stop="end_turn", input_tokens=None, output_tokens=None, model="claude-haiku-5-5")
    assert cost_usd(r, PRICES) is None


def test_cost_and_prefix_and_override():
    r = ModelReply(text="", stop="end_turn", input_tokens=1_000_000, output_tokens=1_000_000, model="anthropic/claude-haiku-5-5")
    assert cost_usd(r, PRICES) == 6.0
    assert cost_usd(r, {"claude-haiku-5-5": (2.0, 3.0)}) == 5.0
    r2 = ModelReply(text="", stop="end_turn", input_tokens=1, output_tokens=1, model="mystery")
    assert cost_usd(r2, PRICES) is None


def test_null_or_non_string_answer_is_unparsed():
    assert parse_answer('{"answer": null}')[2] == "unparsed"
    assert parse_answer('{"answer": 5}')[2] == "unparsed"
    assert parse_answer('{"answer": ["a"]}') == ("", "", "unparsed")
