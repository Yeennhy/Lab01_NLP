import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from .config import DATASET, DATASET_REVISION, MODELS, REGIONS
from .data import prepare_dataset


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def download_dataset(root):
    from huggingface_hub import snapshot_download

    files = [f"test/{region}/{kind}.tar.gz" for region in REGIONS for kind in ("img", "gt")]
    snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION,
                      allow_patterns=files, local_dir=root / "archives", max_workers=4, token=False)
    prepare_dataset(root)


def download_models(root, ids):
    from huggingface_hub import HfApi, snapshot_download

    assets = {asset for key in ids for asset in MODELS[key].assets}

    def download_asset(asset):
        folder = root / asset.folder
        stamp = folder / "asset.json"
        info = json.loads(stamp.read_text(encoding="utf-8")) if stamp.exists() else {}
        required = {name for name in asset.files if "*" not in name}
        recorded = {f["name"] for f in info.get("files", [])}
        if info.get("repo") == asset.repo and required <= recorded and all(
            (folder / f["name"]).is_file() and (folder / f["name"]).stat().st_size == f["size"]
            for f in info.get("files", [])
        ) and info.get("files"):
            print(f"Verified local checkpoint {asset.repo}", flush=True)
            return
        from fnmatch import fnmatch

        details = HfApi().model_info(asset.repo, revision=info.get("revision"), files_metadata=True, token=False)
        files = [{"name": f.rfilename, "size": f.size} for f in details.siblings
                 if any(fnmatch(f.rfilename, pattern) for pattern in asset.files)]
        names = [file["name"] for file in files]
        if not required.issubset(names):
            raise RuntimeError(f"Required files {required - set(names)} missing from {asset.repo}")
        if not any(name.endswith((".safetensors", ".onnx")) for name in names):
            raise RuntimeError(f"No inference weights found for {asset.repo}")
        print(f"Fetching {asset.repo}@{details.sha} ({sum(f['size'] for f in files)/1e9:.2f} GB)", flush=True)
        snapshot_download(asset.repo, revision=details.sha, local_dir=folder,
                          allow_patterns=names, max_workers=2, token=False)
        for file in files:
            if (folder / file["name"]).stat().st_size != file["size"]:
                raise RuntimeError(f"Size mismatch for {asset.repo}/{file['name']}")
        save_json(stamp, {"repo": asset.repo, "revision": details.sha, "files": files})
        print(f"Downloaded and verified {asset.repo}", flush=True)

    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(download_asset, asset): asset for asset in sorted(assets, key=lambda entry: entry.repo)}
        for future, asset in futures.items():
            try:
                future.result()
            except Exception as exc:
                errors.append(f"{asset.repo}: {exc}")
    if errors:
        raise RuntimeError("\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description="Download public OPRB test assets and selected pretrained checkpoints")
    parser.add_argument("target", choices=("all", "dataset", "models", "extract"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    if args.target == "extract":
        prepare_dataset(args.data)
    if args.target in ("all", "dataset"):
        download_dataset(args.data)
    if args.target in ("all", "models"):
        download_models(args.checkpoints, args.models)


if __name__ == "__main__":
    main()
