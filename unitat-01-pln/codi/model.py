"""Models de llenguatge: bigrama (referència) i GPT.

L'estructura segueix la classe "Let's build GPT: from scratch, in code, spelled out"
d'Andrej Karpathy (https://github.com/karpathy/ng-video-lecture, llicència MIT).

Dimensions que apareixen en els comentaris:
    B = lots (batch), T = posicions (temps), C = dimensió del vector (N_EMBD),
    V = mida del vocabulari, H = dimensió d'un cap d'atenció.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F


def init_weights(module: nn.Module) -> None:
    """Pesos inicials xicotets: al principi el model no prefereix cap token.

    Així la pèrdua inicial és aproximadament ln(V), com esperem.
    """
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)


def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Entropia creuada entre les prediccions i els tokens correctes."""
    B, T, V = logits.shape
    # cross_entropy vol una fila per predicció: ajuntem B i T
    return F.cross_entropy(logits.view(B * T, V), targets.view(B * T))


# --------------------------------------------------------------------------
# Model de bigrames
# --------------------------------------------------------------------------

class BigramLanguageModel(nn.Module):
    """Prediu el token següent mirant només el token actual.

    És una taula V x V: la fila del token actual conté les puntuacions
    (logits) de cada possible token següent.
    """

    def __init__(self, vocab_size: int):
        super().__init__()
        self.block_size = None  # no té límit de context: només mira l'últim token
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)
        self.apply(init_weights)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        # idx i targets: (B, T)
        logits = self.token_embedding(idx)                                  # (B, T, V)
        loss = None if targets is None else compute_loss(logits, targets)
        return logits, loss


# --------------------------------------------------------------------------
# Peces del Transformer
# --------------------------------------------------------------------------

class Head(nn.Module):
    """Un cap d'atenció causal: cada posició mira només les anteriors."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Matriu triangular inferior de uns: la màscara causal.
        # És un "buffer": es guarda amb el model, però no s'entrena.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.last_weights = None  # últims pesos d'atenció, per a poder-los dibuixar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        k = self.key(x)                                                     # (B, T, H)
        q = self.query(x)                                                   # (B, T, H)
        # Afinitat entre cada parell de posicions, escalada per sqrt(H)
        scores = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5              # (B, T, T)
        # Màscara causal: les posicions futures reben -infinit
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)
        weights = F.softmax(scores, dim=-1)                                 # (B, T, T)
        self.last_weights = weights.detach()
        weights = self.dropout(weights)
        v = self.value(x)                                                   # (B, T, H)
        return weights @ v                                                  # (B, T, H)


class MultiHeadAttention(nn.Module):
    """Diversos caps d'atenció en paral·lel; els resultats s'ajunten."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)          # (B, T, C)
        return self.dropout(self.proj(out))                                 # (B, T, C)


class FeedForward(nn.Module):
    """Xarxa densa (MLP) que s'aplica a cada posició per separat."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),                                  # (B, T, 4C)
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),                                  # (B, T, C)
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Bloc Transformer: atenció (comunicació) + MLP (càlcul).

    Cada part té normalització abans i una connexió residual (x + ...).
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.attention = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.feed_forward = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln1(x))                                 # (B, T, C)
        x = x + self.feed_forward(self.ln2(x))                              # (B, T, C)
        return x


# --------------------------------------------------------------------------
# GPT
# --------------------------------------------------------------------------

class GPTLanguageModel(nn.Module):
    """Transformer només amb descodificador que prediu el caràcter següent."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int,
                 n_head: int, n_layer: int, dropout: float):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd ha de ser divisible per n_head")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(init_weights)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"La seqüència té {T} tokens; el màxim és {self.block_size}")
        tok = self.token_embedding(idx)                                     # (B, T, C)
        pos = self.position_embedding(torch.arange(T, device=idx.device))   # (T, C)
        x = tok + pos                                                       # (B, T, C)
        x = self.blocks(x)                                                  # (B, T, C)
        x = self.ln_final(x)                                                # (B, T, C)
        logits = self.lm_head(x)                                            # (B, T, V)
        loss = None if targets is None else compute_loss(logits, targets)
        return logits, loss


# Per a reconstruir un model a partir d'un punt de control
MODEL_CLASSES = {"bigram": BigramLanguageModel, "gpt": GPTLanguageModel}


def count_parameters(model: nn.Module) -> int:
    """Nombre de paràmetres entrenables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def generate(model: nn.Module, idx: torch.Tensor, max_new_tokens: int,
             temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
    """Afig `max_new_tokens` tokens a la seqüència `idx` (B, T), d'un en un.

    temperature: divideix els logits. Menys d'1 fa el text més previsible;
                 més d'1, més variat i amb més errors.
    top_k:       si s'indica, només es tria entre els k tokens més probables.
    """
    was_training = model.training
    model.eval()  # sense dropout mentre generem
    for _ in range(max_new_tokens):
        # El GPT només admet block_size tokens: ens quedem amb els últims
        idx_cond = idx if model.block_size is None else idx[:, -model.block_size:]
        logits, _ = model(idx_cond)                                         # (B, T, V)
        logits = logits[:, -1, :] / temperature                             # (B, V)
        if top_k is not None:
            top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))  # (B, k)
            logits[logits < top_values[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)                                   # (B, V)
        idx_next = torch.multinomial(probs, num_samples=1)                  # (B, 1)
        idx = torch.cat((idx, idx_next), dim=1)                             # (B, T+1)
    model.train(was_training)
    return idx
