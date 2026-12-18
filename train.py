"""Training and text generation script for the decoder-only Transformer."""

import argparse
from pathlib import Path
import torch

from model import GPTLanguageModel, TransformerConfig

DEFAULT_TEXT = """
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!

Second Citizen:
One word, good citizens.

First Citizen:
We are accounted poor citizens, the patricians good.
What authority surfeits on would relieve us: if they
would yield us but the superfluity, while it were
wholesome, we might guess they relieved us humanely;
but they think we are too dear: the leanness that
afflicts us, the object of our misery, is as an
inventory to particularize their abundance; our
sufferance is a gain to them. Let us revenge this with
our pikes, ere we become rakes: for the gods know I
speak this in hunger for bread, not in thirst for revenge.
""" * 12


class CharTokenizer:
    """Simple character-level tokenizer."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: GPTLanguageModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: str,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small GPT for next-token prediction.")
    parser.add_argument("--data", type=str, default=None, help="Path to a UTF-8 text file.")
    parser.add_argument("--steps", type=int, default=300, help="Number of training steps.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--block-size", type=int, default=64, help="Context window length.")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate.")
    parser.add_argument("--generate-tokens", type=int, default=200, help="Tokens to generate after training.")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    text = Path(args.data).read_text(encoding="utf-8") if args.data else DEFAULT_TEXT
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=4,
        n_head=4,
        n_embd=128,
        dropout=0.1,
    )
    model = GPTLanguageModel(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | Vocab size: {tokenizer.vocab_size} | Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    eval_interval = max(1, args.steps // 5)

    for step in range(args.steps + 1):
        if step % eval_interval == 0 or step == args.steps:
            losses = estimate_loss(
                model, train_data, val_data, args.block_size, args.batch_size, eval_iters=10, device=device
            )
            print(f"Step {step:4d} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f}")

        if step == args.steps:
            break

        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    prompt = "First Citizen:\n"
    context = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    generated_ids = model.generate(context, max_new_tokens=args.generate_tokens, temperature=0.8, top_k=20)
    print("\n--- Generated Sample ---")
    print(tokenizer.decode(generated_ids[0].tolist()))


if __name__ == "__main__":
    main()
