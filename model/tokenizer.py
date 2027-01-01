from pathlib import Path

from datasets import load_from_disk, load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()

DATASET_DIR = Path("data/tinystories")


def text_batches(split):
    if DATASET_DIR.exists():
        dataset = load_from_disk(str(DATASET_DIR))
    else:
        dataset = load_dataset("roneneldan/TinyStories")
    return (example["text"] for example in dataset[split])


def train():
    trainer = trainers.BpeTrainer(
        vocab_size=8192,
        special_tokens=[
            "<|endoftext|>",
            "<|user|>",
            "<|assistant|>",
            "<|think|>",
        ],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(text_batches("train"), trainer=trainer)
    tok.save("tokenizer.json")


def encode(batch):
    enc = tok.encode_batch(batch["text"])
    eot = tok.token_to_id("<|endoftext|>")
    if eot is None:
        raise RuntimeError("The end-of-text token is missing from the tokenizer")
    return {"ids": [encoding.ids + [eot] for encoding in enc]}


if __name__ == "__main__":
    train()
