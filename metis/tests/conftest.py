import pytest


@pytest.fixture(autouse=True)
def _no_provider_preflight(request, monkeypatch):
    """Most tests replace the model call with a fake and use short model names ("cheap"), so the provider
    env-var pre-flight is switched off for them. Tests marked ``real_preflight`` keep it."""
    if request.node.get_closest_marker("real_preflight"):
        return
    from metis import providers
    monkeypatch.setattr(providers, "check_provider_env", lambda model: None)


@pytest.fixture(autouse=True)
def _round_test_price(request, monkeypatch):
    """Spend-cap tests count calls against a round price; the shipped price is checked in test_prices_match_the_paper."""
    if request.node.name != "test_prices_match_the_paper":
        from metis.prices import PRICES

        monkeypatch.setitem(PRICES, "claude-haiku-5-5", (1.0, 5.0))
