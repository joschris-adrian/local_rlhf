def test_tokenizer_load():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("distilgpt2")
    assert tok.eos_token is not None
