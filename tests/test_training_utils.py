import torch

from nexus_ru.train import get_batch


def test_get_batch_returns_shifted_sequences():
    tokens = torch.arange(100, dtype=torch.long)
    x, y = get_batch(tokens, block_size=8, batch_size=4, device=torch.device("cpu"))
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.all(y[:, -1] == x[:, -1] + 1)
