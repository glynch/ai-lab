from modelkit.providers.base import ModelNotFoundError


def test_error_message_names_the_provider_and_the_missing_model() -> None:
    error = ModelNotFoundError("ollama", "llama", [])

    assert "ollama has no model named 'llama'" in str(error)


def test_error_message_suggests_close_matches() -> None:
    error = ModelNotFoundError("ollama", "qwen3-coder:30", ["qwen3-coder:30b", "gpt-oss:20b"])

    assert "Did you mean: qwen3-coder:30b?" in str(error)


def test_error_message_has_no_suggestion_when_nothing_is_close() -> None:
    error = ModelNotFoundError("ollama", "zzz", ["gpt-oss:20b"])

    assert "Did you mean" not in str(error)