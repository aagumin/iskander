# /// script
# dependencies = ["huggingface_hub>=0.26"]
# ///

from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "ibm-granite/granite-embedding-97m-multilingual-r2"
LOCAL_DIR = Path("models/huggingface/ibm-granite/granite-embedding-97m-multilingual-r2")


def main() -> None:
    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        allow_patterns=[
            "onnx/model.onnx",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    )
    print(path)


if __name__ == "__main__":
    main()
