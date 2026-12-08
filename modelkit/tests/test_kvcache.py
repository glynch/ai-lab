from modelkit.config import ModelConfig
from modelkit.kvcache import kv_cache_bytes
from modelkit.layers import (
    FixedStateLayer,
    FullAttention,
    NoCacheLayer,
    SlidingAttention,
    UnknownLayer,
)

PER_TOKEN = 2 * 2 * 64 * 2  # key and value, 2 KV heads, head dim 64, 2 bytes


def test_full_attention_layers_scale_with_every_token() -> None:
    estimate = kv_cache_bytes(ModelConfig(layers=(FullAttention(2, 64),) * 2), 100)

    assert estimate is not None
    assert estimate.total_bytes == 2 * PER_TOKEN * 100
    assert estimate.sliding_layers == 0


def test_sliding_layers_stop_growing_at_the_window_size() -> None:
    config = ModelConfig(layers=(SlidingAttention(2, 64, 10), FullAttention(2, 64)))
    estimate = kv_cache_bytes(config, 100)

    assert estimate is not None
    assert estimate.total_bytes == PER_TOKEN * (10 + 100)
    assert estimate.sliding_layers == 1


def test_a_window_larger_than_the_context_changes_nothing() -> None:
    config = ModelConfig(layers=(SlidingAttention(2, 64, 1000),) * 2)
    estimate = kv_cache_bytes(config, 100)

    assert estimate is not None
    assert estimate.total_bytes == 2 * PER_TOKEN * 100


def test_kv_heads_can_differ_per_layer() -> None:
    config = ModelConfig(layers=(FullAttention(1, 10), FullAttention(3, 10)))
    estimate = kv_cache_bytes(config, 10)

    assert estimate is not None
    assert estimate.total_bytes == 2 * 2 * 10 * (1 + 3) * 10


def test_fixed_state_and_unknown_layers_add_nothing_but_are_counted() -> None:
    config = ModelConfig(
        layers=(
            FullAttention(2, 64),
            FixedStateLayer("linear attention"),
            NoCacheLayer(),
            UnknownLayer("?"),
        )
    )
    estimate = kv_cache_bytes(config, 100)

    assert estimate is not None
    assert estimate.total_bytes == PER_TOKEN * 100
    assert estimate.fixed_state_layers == 1
    assert estimate.unknown_layers == 1


def test_missing_layers_give_no_estimate() -> None:
    assert kv_cache_bytes(ModelConfig(), 100) is None