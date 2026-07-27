



"""
Download pretrained weights and tokenizer files to local disk.
"""
import os
#os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from pathlib import Path
from huggingface_hub import snapshot_download



def main():
    # print(f"Downloading {MODEL_ID} to {LOCAL_DIR} ...")
    # os.makedirs(LOCAL_DIR, exist_ok=True)
    # snapshot_download(repo_id=MODEL_ID, local_dir=LOCAL_DIR, local_dir_use_symlinks=False)
    # print(f"{MODEL_ID} downloaded.")
    # MODEL_ID_VIT = "Qwen/Qwen3.5-0.8B"
    # LOCAL_DIR_VIT = Path(__file__).parent.parent / "weights" / "Qwen" / "Qwen3.5-0.8B"

    # print(f"Downloading {MODEL_ID_VIT} to {LOCAL_DIR_VIT} ...")
    # os.makedirs(LOCAL_DIR_VIT, exist_ok=True)
    # snapshot_download(repo_id=MODEL_ID_VIT, local_dir=LOCAL_DIR_VIT, local_dir_use_symlinks=False)
    # print(f"{MODEL_ID_VIT} downloaded.")

    MODEL_ID_VIT = "nvidia/C-RADIOv4-SO400M"
    LOCAL_DIR_VIT = Path(__file__).parent.parent / "weights" / "nvidia" / "C-RADIOv4-SO400M"

    print(f"Downloading {MODEL_ID_VIT} to {LOCAL_DIR_VIT} ...")
    os.makedirs(LOCAL_DIR_VIT, exist_ok=True)
    snapshot_download(repo_id=MODEL_ID_VIT, local_dir=LOCAL_DIR_VIT, local_dir_use_symlinks=False)
    print(f"{MODEL_ID_VIT} downloaded.")




if __name__ == "__main__":
    main()





