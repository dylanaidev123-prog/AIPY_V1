import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from tokenizers import Tokenizer

try:
    from .main import GPTConfig, TinyGPT
except ImportError:
    from main import GPTConfig, TinyGPT


TOKENIZER_PATH = Path("tokenizer.json")
CHECKPOINT_DIR = Path("checkpoints")
BASE_CHECKPOINT = CHECKPOINT_DIR / "model.pt"
SFT_CHECKPOINT = CHECKPOINT_DIR / "sft.pt"


def read_json_file(path):
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return data
    return []


def extract_conversation(example):
    if "messages" in example and isinstance(example["messages"], list):
        parts = []
        for message in example["messages"]:
            role = message.get("role", "user")
            content = message.get("content", "")
            if role == "system":
                parts.append(content)
            elif role == "assistant":
                parts.append(f"<|assistant|>{content}")
            else:
                parts.append(f"<|user|>{content}")
        parts.append("<|endoftext|>")
        return "\n".join(parts)

    user = example.get("user") or example.get("instruction") or example.get("prompt")
    assistant = (
        example.get("assistant")
        or example.get("response")
        or example.get("output")
        or example.get("completion")
    )
    if user is not None and assistant is not None:
        return (
            f"<|user|>{str(user).strip()}\n"
            f"<|assistant|>{str(assistant).strip()}\n"
            "<|endoftext|>"
        )

    text = example.get("text")
    if text:
        return str(text).strip()
    return None


def load_custom_dataset(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"No existe la carpeta: {folder}")

    texts = []
    json_files = sorted(folder.rglob("*.json")) + sorted(folder.rglob("*.jsonl"))
    text_files = sorted(folder.rglob("*.txt"))

    for path in json_files:
        try:
            if path.suffix.lower() == ".jsonl":
                with path.open("r", encoding="utf-8") as file:
                    examples = [
                        json.loads(line)
                        for line in file
                        if line.strip()
                    ]
            else:
                examples = read_json_file(path)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            print(f"Omitiendo {path}: {error}")
            continue

        for example in examples:
            if isinstance(example, dict):
                text = extract_conversation(example)
                if text:
                    texts.append(text)

    for path in text_files:
        try:
            text = path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError as error:
            print(f"Omitiendo {path}: {error}")
            continue
        if text:
            texts.append(text)

    if not texts:
        raise ValueError(
            f"No se encontraron ejemplos validos en {folder}. "
            "Usa JSON/JSONL con user+assistant o TXT con texto plano."
        )

    print(f"{len(texts)} ejemplos cargados desde {folder}")
    return texts


def load_fineweb_edu(dataset_name, config_name, split, limit):
    dataset = load_dataset(dataset_name, config_name, split=split)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return dataset


def make_training_batch(
    custom_texts,
    fineweb_dataset,
    tokenizer,
    batch_size,
    block_size,
    rng,
):
    inputs = []
    targets = []

    while len(inputs) < batch_size:
        if fineweb_dataset is not None and rng.random() < 0.15:
            text = fineweb_dataset[rng.randrange(len(fineweb_dataset))]["text"]
        else:
            text = rng.choice(custom_texts)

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


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_sft(
    custom_folder,
    fineweb_dataset=None,
    fineweb_config="sample-10BT",
    fineweb_split="train",
    fineweb_limit=5000,
    steps=500,
    batch_size=4,
    learning_rate=3e-5,
):
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"No existe {TOKENIZER_PATH}. Entrena primero el tokenizer."
        )
    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"No existe {BASE_CHECKPOINT}. Entrena primero el modelo base."
        )

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    custom_texts = load_custom_dataset(custom_folder)

    fineweb = None
    if fineweb_dataset:
        print(f"Cargando FineWeb-Edu: {fineweb_dataset}/{fineweb_config}")
        fineweb = load_fineweb_edu(
            fineweb_dataset,
            fineweb_config,
            fineweb_split,
            fineweb_limit,
        )
        print(f"{len(fineweb)} textos cargados de FineWeb-Edu")

    checkpoint = torch.load(BASE_CHECKPOINT, map_location="cpu")
    config = GPTConfig(**checkpoint["config"])
    device = get_device()
    model = TinyGPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    rng = random.Random(42)

    model.train()
    for step in range(1, steps + 1):
        input_ids, target_ids = make_training_batch(
            custom_texts,
            fineweb,
            tokenizer,
            batch_size,
            config.block_size,
            rng,
        )
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(input_ids, target_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % 10 == 0 or step == steps:
            print(f"SFT step {step}/{steps} loss {loss.item():.4f}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": vars(config),
        },
        SFT_CHECKPOINT,
    )
    print(f"Modelo SFT guardado en: {SFT_CHECKPOINT}")
    return model, tokenizer, device


def parse_args():
    parser = argparse.ArgumentParser(description="Ajuste fino del TinyGPT")
    parser.add_argument("--custom-folder", required=True)
    parser.add_argument(
        "--fineweb-dataset",
        default=None,
        help="Nombre en Hugging Face, por ejemplo HuggingFaceFW/fineweb-edu",
    )
    parser.add_argument("--fineweb-config", default="sample-10BT")
    parser.add_argument("--fineweb-split", default="train")
    parser.add_argument("--fineweb-limit", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_sft(
        args.custom_folder,
        fineweb_dataset=args.fineweb_dataset,
        fineweb_config=args.fineweb_config,
        fineweb_split=args.fineweb_split,
        fineweb_limit=args.fineweb_limit,
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )