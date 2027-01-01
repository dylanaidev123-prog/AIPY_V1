import argparse
import random
from pathlib import Path

import torch
from datasets import load_dataset, load_from_disk
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)

try:
    from .main import GPTConfig, TinyGPT
except ImportError:
    from main import GPTConfig, TinyGPT


DATASET_DIR = Path("data/tinystories")
TOKENIZER_PATH = Path("tokenizer.json")
CHECKPOINT_DIR = Path("checkpoints")

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()


def load_training_dataset(split="train"):
    if DATASET_DIR.exists():
        dataset = load_from_disk(str(DATASET_DIR))
    else:
        dataset = load_dataset("roneneldan/TinyStories")
    return dataset[split]


def text_batches(split="train", limit=None):
    dataset = load_training_dataset(split)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return (example["text"] for example in dataset)


def train_tokenizer(vocab_size=8192, limit=None):
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[
            "<|endoftext|>",
            "<|user|>",
            "<|assistant|>",
            "<|think|>",
        ],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(text_batches("train", limit=limit), trainer=trainer)
    tok.save(str(TOKENIZER_PATH))
    print(f"Tokenizer guardado en: {TOKENIZER_PATH}")
    return tok


def load_tokenizer():
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"No existe {TOKENIZER_PATH}. Ejecuta primero: "
            "python model/train.py --train-tokenizer"
        )
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def encode(batch):
    encodings = tok.encode_batch(batch["text"])
    eot = tok.token_to_id("<|endoftext|>")
    if eot is None:
        raise RuntimeError("The end-of-text token is missing from the tokenizer")
    return {"ids": [encoding.ids + [eot] for encoding in encodings]}


def make_batch(
    dataset,
    tokenizer,
    batch_size,
    block_size,
    rng,
):
    inputs = []
    targets = []

    while len(inputs) < batch_size:
        index = rng.randrange(len(dataset))
        text = dataset[index]["text"]
        ids = tokenizer.encode(text).ids
        eot = tokenizer.token_to_id("<|endoftext|>")
        if eot is not None:
            ids.append(eot)

        if len(ids) < block_size + 1:
            continue

        start = rng.randint(0, len(ids) - block_size - 1)
        sequence = ids[start : start + block_size + 1]
        inputs.append(sequence[:-1])
        targets.append(sequence[1:])

    return (
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def train_model(
    steps=200,
    batch_size=4,
    block_size=128,
    n_embd=256,
    n_layer=6,
    n_head=8,
    learning_rate=3e-4,
    resume=False,
    resume_from=None,
    save_every=100,
):
    tokenizer = load_tokenizer()
    dataset = load_training_dataset("train")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    checkpoint_path = Path(
        resume_from
        if resume_from is not None
        else CHECKPOINT_DIR / "model.pt"
    )
    checkpoint = None
    if resume or resume_from is not None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"No existe el checkpoint: {checkpoint_path}"
            )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if checkpoint is not None:
        config = GPTConfig(**checkpoint["config"])
    else:
        config = GPTConfig(
            vocab_size=tokenizer.get_vocab_size(),
            block_size=block_size,
            n_embd=n_embd,
            n_layer=n_layer,
            n_head=n_head,
            dropout=0.1,
        )

    model = TinyGPT(config).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.1,
    )
    if checkpoint is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    rng = random.Random(
        checkpoint["rng_state"]["seed"]
        if checkpoint is not None and checkpoint.get("rng_state")
        else 42
    )
    completed_steps = (
        checkpoint.get("completed_steps", 0)
        if checkpoint is not None
        else 0
    )
    if checkpoint is not None:
        print(
            f"Reanudando desde {checkpoint_path} "
            f"(paso total guardado: {completed_steps})"
        )

    def save_checkpoint():
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "config": vars(config),
                "completed_steps": completed_steps,
                "rng_state": {"seed": 42},
            },
            CHECKPOINT_DIR / "model.pt",
        )

    model.train()
    for step in range(1, steps + 1):
        input_ids, target_ids = make_batch(
            dataset,
            tokenizer,
            batch_size,
            block_size,
            rng,
        )
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(input_ids, target_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        completed_steps += 1

        if step == 1 or step % 10 == 0 or step == steps:
            print(f"step {step}/{steps} loss {loss.item():.4f}")

        if save_every > 0 and completed_steps % save_every == 0:
            save_checkpoint()
            print(f"Checkpoint guardado en: {CHECKPOINT_DIR / 'model.pt'}")

    save_checkpoint()
    print(f"Modelo guardado en: {checkpoint_path}")
    return model, tokenizer, device


def generate_text(
    prompt,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50,
):
    tokenizer = load_tokenizer()
    checkpoint_path = CHECKPOINT_DIR / "model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No existe {checkpoint_path}. Entrena primero el modelo."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = GPTConfig(**checkpoint["config"])
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model = TinyGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])

    prompt_ids = torch.tensor(
        [tokenizer.encode(prompt).ids],
        dtype=torch.long,
        device=device,
    )
    generated = model.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    print(tokenizer.decode(generated[0].tolist()))


def parse_args():
    parser = argparse.ArgumentParser(description="Entrena el TinyGPT")
    parser.add_argument("--train-tokenizer", action="store_true")
    parser.add_argument("--train-model", action="store_true")
    parser.add_argument("--generate", type=str)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument(
        "--tokenizer-limit",
        type=int,
        default=None,
        help="Limita los ejemplos usados para entrenar el tokenizer.",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--n-embd", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continua desde checkpoints/model.pt.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Ruta alternativa de un checkpoint para continuar.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=100,
        help="Guarda checkpoints/model.pt cada N pasos nuevos.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.train_tokenizer:
        train_tokenizer(args.vocab_size, limit=args.tokenizer_limit)
    if args.train_model:
        train_model(
            steps=args.steps,
            batch_size=args.batch_size,
            block_size=args.block_size,
            n_embd=args.n_embd,
            n_layer=args.n_layer,
            n_head=args.n_head,
            learning_rate=args.learning_rate,
            resume=args.resume,
            resume_from=args.resume_from,
            save_every=args.save_every,
        )
    if args.generate is not None:
        generate_text(
            args.generate,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
    if not (args.train_tokenizer or args.train_model or args.generate is not None):
        print(
            "Usa --train-tokenizer, --train-model o "
            '--generate "Una vez..."'
        )


if __name__ == "__main__":
    main()