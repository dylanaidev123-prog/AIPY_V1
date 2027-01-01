from pathlib import Path

from datasets import load_dataset


DATASET_NAME = "roneneldan/TinyStories"
DEFAULT_OUTPUT_DIR = Path("data/tinystories")


def prepare_dataset(output_dir=DEFAULT_OUTPUT_DIR):
    dataset = load_dataset(DATASET_NAME)

    for split in dataset:
        dataset[split] = dataset[split].filter(
            lambda example: bool(example["text"].strip())
        )

    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_dir))

    print(f"Dataset preparado y guardado en: {output_dir}")
    for split, split_dataset in dataset.items():
        print(f"{split}: {len(split_dataset)} ejemplos")


if __name__ == "__main__":
    prepare_dataset()