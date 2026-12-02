"""Price table (USD per million tokens, input/output). Check provider pricing: these drift."""

from __future__ import annotations

from metis.providers import ModelReply

# check provider pricing; agent.yaml `prices` overrides this table.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-fable-5-2": (8.0, 40.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1": (2.0, 8.0),
    "gpt-5": (1.25, 10.0),
    "qwen3-235b": (0.36, 1.80),
    "deepseek-v3.2": (0.74, 2.22),
}


def price_key(model: str) -> str:
    """Model id after the last '/', so routing prefixes are not part of the key."""
    return model.rsplit("/", 1)[-1]


def cost_usd(reply: ModelReply, prices: dict[str, tuple[float, float]]) -> float | None:
    """Cost of one call, or None if token counts or the model's price are unknown."""
    if reply.input_tokens is None or reply.output_tokens is None:
        return None
    price = prices.get(price_key(reply.model))
    if price is None:
        return None
    return (reply.input_tokens * price[0] + reply.output_tokens * price[1]) / 1_000_000
