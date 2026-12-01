import pytest


@pytest.fixture(autouse=True)
def _no_provider_preflight(request, monkeypatch):
    """Most tests replace the model call with a fake and use short model names ("cheap"), so the provider
    env-var pre-flight is switched off for them. Tests marked ``real_preflight`` keep it."""
    if request.node.get_closest_marker("real_preflight"):
        return
    from metis import providers
    monkeypatch.setattr(providers, "check_provider_env", lambda model: None)
