"""Comprovacions de la unitat 1. Executeu-les amb:  pytest -v

Usen models menuts perquè tarden pocs segons.
"""

import math

import pytest
import torch

import config
from data import get_batch, load_text, split_data
from model import BigramLanguageModel, GPTLanguageModel, count_parameters, generate
from tokenizer import CharTokenizer

VOCAB_SIZE = 98  # mida del vocabulari del corpus


def tiny_gpt(vocab_size=VOCAB_SIZE, block_size=16, dropout=0.0):
    """Un GPT xicotet per a provar ràpid."""
    return GPTLanguageModel(vocab_size, block_size, n_embd=32, n_head=4,
                            n_layer=2, dropout=dropout)


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(config.SEED)


# --- Tokenitzador ---------------------------------------------------------

def test_tokenizer_roundtrip():
    text = "¡Bòn día! La barraca, a la vora del camí."
    tokenizer = CharTokenizer(text)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_tokenizer_vocabulary_is_sorted_and_unique():
    tokenizer = CharTokenizer("banana")
    assert tokenizer.chars == ["a", "b", "n"]
    assert tokenizer.vocab_size == 3
    assert tokenizer.encode("nab") == [2, 0, 1]


def test_tokenizer_rejects_unknown_characters():
    tokenizer = CharTokenizer("abc")
    with pytest.raises(ValueError):
        tokenizer.encode("abz")


def test_corpus_vocabulary_size():
    text = load_text(config.DATA_PATH)
    assert CharTokenizer(text).vocab_size == VOCAB_SIZE


# --- Dades ----------------------------------------------------------------

def test_split_data():
    data = torch.arange(100)
    train, val = split_data(data, 0.9)
    assert len(train) == 90 and len(val) == 10
    assert torch.equal(torch.cat([train, val]), data)


def test_batch_shapes_and_shift():
    data = torch.arange(1000)
    x, y = get_batch(data, batch_size=4, block_size=8)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    # y és x desplaçada una posició: amb data = 0, 1, 2... y = x + 1
    assert torch.equal(y, x + 1)


# --- Comprovació 1: pèrdua inicial ≈ ln(V) --------------------------------

@pytest.mark.parametrize("make_model", [lambda: BigramLanguageModel(VOCAB_SIZE), tiny_gpt],
                         ids=["bigram", "gpt"])
def test_initial_loss_is_ln_vocab_size(make_model):
    model = make_model()
    x = torch.randint(VOCAB_SIZE, (8, 16))
    y = torch.randint(VOCAB_SIZE, (8, 16))
    _, loss = model(x, y)
    assert loss.item() == pytest.approx(math.log(VOCAB_SIZE), abs=0.05)


# --- Comprovació 2: el model pot sobreajustar un lot menut ----------------

def test_gpt_overfits_one_small_batch():
    model = tiny_gpt()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(VOCAB_SIZE, (4, 16))
    y = torch.randint(VOCAB_SIZE, (4, 16))
    for _ in range(200):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # Partim de ln(98) ≈ 4,58; si aprén bé, quasi memoritza el lot
    assert loss.item() < 0.1


# --- Comprovació 3: màscara causal ----------------------------------------

def test_causal_mask_future_does_not_change_past():
    model = tiny_gpt()
    model.eval()  # sense dropout, perquè la comparació siga exacta
    x = torch.randint(VOCAB_SIZE, (1, 16))
    changed = x.clone()
    t = 10
    changed[0, t] = (x[0, t] + 1) % VOCAB_SIZE  # canviem un token "futur"
    logits_a, _ = model(x)
    logits_b, _ = model(changed)
    # Les posicions anteriors a t no han de canviar...
    assert torch.allclose(logits_a[:, :t], logits_b[:, :t])
    # ...però la posició t sí
    assert not torch.allclose(logits_a[:, t], logits_b[:, t])


def test_attention_weights_are_lower_triangular():
    model = tiny_gpt()
    model.eval()
    model(torch.randint(VOCAB_SIZE, (1, 16)))
    weights = model.blocks[0].attention.heads[0].last_weights[0]            # (T, T)
    assert torch.all(torch.triu(weights, diagonal=1) == 0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(16))


# --- Model i generació ----------------------------------------------------

def test_class_configuration_parameter_count():
    model = GPTLanguageModel(VOCAB_SIZE, config.BLOCK_SIZE, config.N_EMBD,
                             config.N_HEAD, config.N_LAYER, config.DROPOUT)
    assert 800_000 < count_parameters(model) < 850_000


def test_gpt_rejects_too_long_sequences():
    model = tiny_gpt(block_size=16)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 17), dtype=torch.long))


@pytest.mark.parametrize("make_model", [lambda: BigramLanguageModel(VOCAB_SIZE), tiny_gpt],
                         ids=["bigram", "gpt"])
def test_generate_length_and_range(make_model):
    model = make_model()
    start = torch.zeros((2, 1), dtype=torch.long)
    out = generate(model, start, max_new_tokens=40)  # més llarg que block_size
    assert out.shape == (2, 41)
    assert out.min() >= 0 and out.max() < VOCAB_SIZE


def test_generate_top_k_1_is_deterministic():
    model = tiny_gpt()
    start = torch.zeros((1, 1), dtype=torch.long)
    torch.manual_seed(1)
    out_a = generate(model, start, 20, top_k=1)
    torch.manual_seed(2)
    out_b = generate(model, start, 20, top_k=1)
    assert torch.equal(out_a, out_b)
