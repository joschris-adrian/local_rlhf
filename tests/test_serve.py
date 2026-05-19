def test_chat_fn_output():
    from src.serve import dpo_chat_fn
    result = dpo_chat_fn("What is RLHF?")
    assert isinstance(result, str)
    assert len(result) > 0
