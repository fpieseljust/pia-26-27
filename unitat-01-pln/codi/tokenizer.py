"""Tokenitzador per caràcters: text <-> llista de números."""


class CharTokenizer:
    """Cada caràcter diferent del text rep un número (el seu identificador)."""

    def __init__(self, text: str):
        # El vocabulari són els caràcters diferents, en ordre
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        # Dos diccionaris: de caràcter a número i de número a caràcter
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        """Converteix un text en una llista de números."""
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"Caràcters que no són en el vocabulari: {unknown}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        """Converteix una llista de números (o un tensor 1D) en text."""
        return "".join(self.itos[int(i)] for i in ids)
