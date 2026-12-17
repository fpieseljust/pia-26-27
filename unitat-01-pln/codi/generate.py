"""Genera text amb un model entrenat.

Ús:
    python generate.py
    python generate.py --prompt "La barraca" --temperature 0.8 --top-k 20
    python generate.py --checkpoint bigram.pt --tokens 200
"""

import argparse

import torch

import config
from model import MODEL_CLASSES, generate
from tokenizer import CharTokenizer


def load_model(path, device: str):
    """Reconstrueix el model i el tokenitzador a partir d'un punt de control."""
    checkpoint = torch.load(path, map_location=device)
    tokenizer = CharTokenizer("".join(checkpoint["chars"]))
    model = MODEL_CLASSES[checkpoint["kind"]](**checkpoint["model_args"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera text amb un model entrenat.")
    parser.add_argument("--checkpoint", default=str(config.CODE_DIR / "gpt.pt"))
    parser.add_argument("--prompt", default="\n", help="text inicial")
    parser.add_argument("--tokens", type=int, default=config.MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = config.get_device()
    model, tokenizer = load_model(args.checkpoint, device)

    try:
        prompt_ids = tokenizer.encode(args.prompt)
    except ValueError as error:
        parser.error(str(error))

    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)   # (1, T)
    out = generate(model, context, args.tokens, args.temperature, args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
