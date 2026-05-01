def test_chat_fn_output():
    from src.serve import chat_fn
    result = chat_fn("What is RLHF?")
    assert isinstance(result, str)
    assert len(result) > 0
