from modelkit.layers import (
    FixedStateLayer,
    FullAttention,
    NoCacheLayer,
    SlidingAttention,
    UnknownLayer,
)


def test_full_attention_caches_a_key_and_value_per_token() -> None:
    assert FullAttention(kv_heads=2, head_dim=64).growing_cache_bytes(100) == 2 * 2 * 64 * 2 * 100


def test_sliding_attention_stops_growing_at_its_window() -> None:
    layer = SlidingAttention(kv_heads=2, head_dim=64, window=10)

    assert layer.growing_cache_bytes(100) == 2 * 2 * 64 * 2 * 10


def test_sliding_attention_below_its_window_grows_like_full_attention() -> None:
    layer = SlidingAttention(kv_heads=2, head_dim=64, window=1000)

    assert layer.growing_cache_bytes(100) == FullAttention(2, 64).growing_cache_bytes(100)


def test_layers_without_a_growing_cache_report_zero() -> None:
    assert FixedStateLayer("mamba").growing_cache_bytes(100) == 0
    assert NoCacheLayer().growing_cache_bytes(100) == 0
    assert UnknownLayer("?").growing_cache_bytes(100) == 0


def test_labels_describe_each_kind_of_layer() -> None:
    assert FullAttention(2, 64).label == "full attention"
    assert SlidingAttention(2, 64, 1024).label == "sliding window attention (1,024 tokens)"
    assert FixedStateLayer("linear attention").label == "linear attention"
    assert NoCacheLayer().label == "no cache"
    assert UnknownLayer("X").label == "unknown (X)"


def test_equal_layers_compare_equal() -> None:
    assert FullAttention(2, 64) == FullAttention(2, 64)
    assert FullAttention(2, 64) != FullAttention(4, 64)