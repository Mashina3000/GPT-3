import torch

from nexus_ru.sft_train import get_sft_batch, load_rows


def test_sft_batch_masks_prompt_tokens():
    ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.uint16)
    masks = torch.tensor([[0, 0, 1, 1, 0], [0, 1, 1, 0, 0]], dtype=torch.uint8)
    x, y = get_sft_batch(ids, masks, batch_size=2, device=torch.device("cpu"))
    assert x.shape == (2, 4)
    assert y.shape == (2, 4)
    assert torch.all((y == -100) | (y >= 0))
    assert (y == -100).any()


def test_load_sft_memmap_rows(tmp_path):
    import numpy as np

    ids_path = tmp_path / "train_ids.bin"
    mask_path = tmp_path / "train_mask.bin"
    np.asarray([[1, 2, 3], [4, 5, 6]], dtype="<u2").tofile(ids_path)
    np.asarray([[0, 1, 1], [0, 1, 0]], dtype="u1").tofile(mask_path)
    ids, masks = load_rows(ids_path, mask_path, sequence_length=3)
    assert ids.shape == (2, 3)
    assert masks.shape == (2, 3)
