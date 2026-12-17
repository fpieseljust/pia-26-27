"""Hiperparàmetres i rutes de la unitat.

Tots els valors que es poden canviar estan ací. Els valors de partida són
ràpids: l'entrenament del GPT tarda uns minuts en un portàtil sense GPU.
Per a obtindre millor text (i tardar més), vegeu els comentaris "Millor:".
"""

from pathlib import Path

import torch

# --- Rutes ----------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
DATA_PATH = CODE_DIR.parent / "dades" / "corpus.txt"

# --- Reproductibilitat ----------------------------------------------------
SEED = 1337

# --- Dades ----------------------------------------------------------------
TRAIN_FRACTION = 0.9      # 90 % per a entrenar, 10 % per a validar

# --- Model GPT ------------------------------------------------------------
BLOCK_SIZE = 64           # context: caràcters anteriors que veu el model. Millor: 128-256
N_EMBD = 128              # dimensió de cada vector. Millor: 192-384
N_HEAD = 4                # caps d'atenció; N_EMBD ha de ser divisible per N_HEAD. Millor: 6
N_LAYER = 4               # blocs Transformer. Millor: 6
DROPOUT = 0.1             # Millor (en models grans): 0.2

# --- Entrenament ----------------------------------------------------------
BATCH_SIZE = 32           # seqüències per pas. Millor: 64
LEARNING_RATE = 1e-3      # Millor (en models grans): 3e-4
MAX_ITERS = 3000          # passos d'entrenament. Millor: 10000 o més
EVAL_INTERVAL = 300       # cada quants passos es mesura la pèrdua
EVAL_ITERS = 50           # lots que es fan servir per a mesurar-la. Millor: 200

# --- Generació ------------------------------------------------------------
MAX_NEW_TOKENS = 500      # caràcters que es generen
TEMPERATURE = 1.0         # < 1: més previsible; > 1: més arriscat
TOP_K = None              # si és un número, només es tria entre els K més probables


def get_device() -> str:
    """Tria el millor dispositiu disponible: CUDA, després MPS i, si no, CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
