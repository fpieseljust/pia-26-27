"""Càrrega del corpus i preparació dels lots d'entrenament i validació."""

from pathlib import Path

import torch


def load_text(path) -> str:
    """Llig el corpus sencer com un sol text."""
    return Path(path).read_text(encoding="utf-8")


def split_data(data: torch.Tensor, train_fraction: float):
    """Divideix la seqüència en dues parts: entrenament (principi) i validació (final)."""
    n = int(train_fraction * len(data))
    return data[:n], data[n:]


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device="cpu"):
    """Tria `batch_size` fragments a l'atzar de `block_size` tokens.

    x és l'entrada i y és la mateixa seqüència desplaçada una posició:
    en cada posició t, el model ha de predir y[t], que és el token que ve després de x[t].
    """
    starts = torch.randint(len(data) - block_size, (batch_size,))           # (B,)
    x = torch.stack([data[i:i + block_size] for i in starts])               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])       # (B, T)
    return x.to(device), y.to(device)
