from datasets import load_dataset

from autovalueat.config import (
    DATASET_NAME,
    RAW_DATA_PATH
)


def extract():

    dataset = load_dataset(
        DATASET_NAME,
        split="train"
    )

    RAW_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_parquet(str(RAW_DATA_PATH))

    print(f"Extracted {len(dataset)} records")
    print(f"Saved to {RAW_DATA_PATH}")


if __name__ == "__main__":
    extract()