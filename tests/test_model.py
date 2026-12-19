import torch

from nexus_ru.model import GPTLanguageModel, ModelConfig


def test_model_forward_and_loss():
    config = ModelConfig(
        vocab_size=300,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
    )
    model = GPTLanguageModel(config)
    x = torch.randint(0, config.vocab_size, (2, 12))
    y = torch.randint(0, config.vocab_size, (2, 12))
    logits, loss = model(x, y)
    assert logits.shape == (2, 12, config.vocab_size)
    assert loss is not None and torch.isfinite(loss)


def test_model_generation_preserves_prompt():
    config = ModelConfig(
        vocab_size=300,
        block_size=8,
        n_layer=1,
        n_head=2,
        n_embd=16,
        dropout=0.0,
    )
    model = GPTLanguageModel(config).eval()
    prompt = torch.tensor([[1, 2, 3]])
    result = model.generate(prompt, 4, top_k=10, top_p=0.9)
    assert result.shape == (1, 7)
    assert torch.equal(result[:, :3], prompt)
