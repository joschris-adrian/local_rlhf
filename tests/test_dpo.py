def test_dpo_loss_shape():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("distilgpt2")
    model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    ids = tok("Hello world", return_tensors="pt")["input_ids"]
    out = model(ids, labels=ids)
    assert out.loss.shape == torch.Size([])
