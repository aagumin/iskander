# /// script
# dependencies = ["huggingface_hub>=0.26"]
# ///

from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "onnxmodelzoo/mnist-12"
FILENAME = "mnist-12.onnx"
LOCAL_DIR = Path("models/huggingface/onnxmodelzoo/mnist-12")


def main() -> None:
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=LOCAL_DIR,
    )
    print(path)


if __name__ == "__main__":
    main()
