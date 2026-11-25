from dsal.rca.hybrid import merge

RULES_REAL = {
    "is_real_change": True,
    "is_expected": False,
    "data_issue": False,
    "root_causes": [{"dimension": "channel", "value": "app", "direction": "down"}],
}
RULES_NOISE = {**RULES_REAL, "is_real_change": False, "root_causes": []}


def _llm(**flags):
    return {
        "is_real_change": True,
        "is_expected": False,
        "data_issue": False,
        "root_causes": [{"dimension": "region", "value": "West", "direction": "down"}],
        **flags,
    }


def test_data_issue_from_the_agent_wins():
    assert merge(_llm(data_issue=True), RULES_REAL)["data_issue"]


def test_insignificant_change_is_noise_even_if_the_agent_calls_it_expected():
    assert merge(_llm(is_expected=True), RULES_NOISE) == RULES_NOISE


def test_expected_real_change_uses_agent_report_otherwise_rules():
    assert merge(_llm(is_expected=True), RULES_REAL)["is_expected"]
    plain = merge(_llm(), RULES_REAL)
    assert plain["root_causes"] == RULES_REAL["root_causes"] and not plain["is_expected"]


def test_missing_agent_report_falls_back_to_rules():
    assert merge(None, RULES_REAL) == RULES_REAL
