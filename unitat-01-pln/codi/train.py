"""Entrena un model de llenguatge i en guarda el millor punt de control.

Ús:
    python train.py                    # GPT amb la configuració de config.py
    python train.py --model bigram     # model de bigrames (referència)
    python train.py --max-iters 500    # menys passos, per a una prova ràpida

Resultats (en la carpeta codi/):
    gpt.pt / bigram.pt                 punt de control amb la millor pèrdua de validació
    losses-gpt.csv / losses-bigram.csv pèrdues per a dibuixar les corbes
"""

import argparse
import csv
import math
import time

import torch

import config
from data import get_batch, load_text, split_data
from model import MODEL_CLASSES, count_parameters, generate
from tokenizer import CharTokenizer


@torch.no_grad()
def estimate_loss(model, splits: dict, eval_iters: int, batch_size: int,
                  block_size: int, device: str) -> dict:
    """Pèrdua mitjana sobre uns quants lots de cada partició.

    Un sol lot és sorollós; la mitjana de molts dona una mesura més estable.
    """
    was_training = model.training
    model.eval()  # sense dropout mentre mesurem
    result = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        result[name] = losses.mean().item()
    model.train(was_training)
    return result


def model_arguments(kind: str, vocab_size: int) -> dict:
    """Arguments per a construir el model; es guarden en el punt de control."""
    if kind == "bigram":
        return {"vocab_size": vocab_size}
    return {
        "vocab_size": vocab_size,
        "block_size": config.BLOCK_SIZE,
        "n_embd": config.N_EMBD,
        "n_head": config.N_HEAD,
        "n_layer": config.N_LAYER,
        "dropout": config.DROPOUT,
    }


def save_checkpoint(path, kind, model_args, model, tokenizer, step, val_loss) -> None:
    """Guarda tot el que cal per a tornar a carregar el model i generar text."""
    torch.save(
        {
            "kind": kind,                       # "gpt" o "bigram"
            "model_args": model_args,           # mides del model
            "state_dict": model.state_dict(),   # tots els pesos
            "chars": tokenizer.chars,           # el vocabulari
            "step": step,
            "val_loss": val_loss,
        },
        path,
    )


def save_losses(path, history: list[dict]) -> None:
    """Guarda les pèrdues en CSV: step, train, val, seconds."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train", "val", "seconds"])
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena un model de llenguatge.")
    parser.add_argument("--model", choices=MODEL_CLASSES, default="gpt")
    parser.add_argument("--max-iters", type=int, default=config.MAX_ITERS)
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    device = config.get_device()

    # 1. Dades: text -> números -> entrenament i validació
    text = load_text(config.DATA_PATH)
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)          # (N,)
    train_data, val_data = split_data(data, config.TRAIN_FRACTION)
    splits = {"train": train_data, "val": val_data}

    # 2. Model i optimitzador
    model_args = model_arguments(args.model, tokenizer.vocab_size)
    model = MODEL_CLASSES[args.model](**model_args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    checkpoint_path = config.CODE_DIR / f"{args.model}.pt"
    losses_path = config.CODE_DIR / f"losses-{args.model}.csv"

    print(f"Model: {args.model} | paràmetres: {count_parameters(model):,} | dispositiu: {device}")
    print(f"Vocabulari: {tokenizer.vocab_size} caràcters | pèrdua inicial esperada ln(V) = "
          f"{math.log(tokenizer.vocab_size):.4f}")
    print(f"Tokens d'entrenament: {len(train_data):,} | de validació: {len(val_data):,}")

    # 3. Bucle d'entrenament
    history = []
    best_val = math.inf
    start = time.time()
    for step in range(args.max_iters + 1):
        # De tant en tant: mesurar les pèrdues i guardar si el model ha millorat
        if step % config.EVAL_INTERVAL == 0 or step == args.max_iters:
            losses = estimate_loss(model, splits, config.EVAL_ITERS,
                                   config.BATCH_SIZE, config.BLOCK_SIZE, device)
            seconds = time.time() - start
            history.append({"step": step, "train": round(losses["train"], 4),
                            "val": round(losses["val"], 4), "seconds": round(seconds, 1)})
            mark = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(checkpoint_path, args.model, model_args, model,
                                tokenizer, step, best_val)
                mark = "  (guardat)"
            print(f"pas {step:5d} | entrenament {losses['train']:.4f} | "
                  f"validació {losses['val']:.4f} | {seconds:6.1f} s{mark}")
        if step == args.max_iters:
            break

        # Un pas d'entrenament: lot -> pèrdua -> gradients -> actualitzar pesos
        x, y = get_batch(train_data, config.BATCH_SIZE, config.BLOCK_SIZE, device)  # (B, T)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    save_losses(losses_path, history)
    total = time.time() - start
    print(f"\nTemps total: {total / 60:.1f} min ({1000 * total / max(args.max_iters, 1):.0f} ms per pas)")
    print(f"Millor pèrdua de validació: {best_val:.4f} -> {checkpoint_path.name}")
    print(f"Pèrdues guardades en {losses_path.name}")

    # 4. Una mostra de text amb el model final
    torch.manual_seed(config.SEED)
    context = torch.tensor([tokenizer.encode("\n")], dtype=torch.long, device=device)  # (1, 1)
    sample = generate(model, context, max_new_tokens=300)
    print("\n--- Mostra ---")
    print(tokenizer.decode(sample[0].tolist()))


if __name__ == "__main__":
    main()
