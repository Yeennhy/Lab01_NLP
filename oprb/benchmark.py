import argparse
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sqlite3
from time import perf_counter

from .config import CORE_MODELS, DATASET, DATASET_REVISION, MODELS
from .data import collect_pages, read_reference, select_pages
from .metrics import normalize, score
from .models import device_for, load_model


def asset_metadata(spec, root):
    assets = []
    for asset in spec.assets:
        folder = root / asset.folder
        stamp = folder / "asset.json"
        if not stamp.is_file():
            raise FileNotFoundError(f"Missing {stamp}. Run python -m oprb.download models first.")
        details = json.loads(stamp.read_text(encoding="utf-8"))
        if details.get("repo") != asset.repo:
            raise ValueError(f"Unexpected repository in {stamp}")
        for file in details["files"]:
            path = folder / file["name"]
            if not path.is_file() or path.stat().st_size != file["size"]:
                raise ValueError(f"Missing or incomplete checkpoint file {path}")
        assets.append(details)
    return assets


def run_config(args, spec, model_id, pages, device):
    import torch

    versions = {}
    for name in ("torch", "torchvision", "transformers", "bitsandbytes", "paddlepaddle",
                 "paddlepaddle-gpu", "paddleocr", "paddlex", "onnxruntime", "onnxruntime-gpu", "rapidfuzz", "pillow"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    code = sha256()
    for filename in ("benchmark.py", "config.py", "data.py", "metrics.py", "models.py"):
        code.update(Path(__file__).with_name(filename).read_bytes())
    assets = asset_metadata(spec, args.checkpoints)
    return {
        "dataset": DATASET, "dataset_revision": DATASET_REVISION, "split": "test", "inference_only": True,
        "selection": args.mode, "seed": args.seed, "page_ids": [p.key for p in pages],
        "model_id": model_id, "model": asdict(spec), "assets": assets,
        "device": device, "hardware": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
        "platform": platform.platform(), "python": platform.python_version(), "packages": versions,
        "cpu_threads": args.cpu_threads, "max_pixels": args.max_pixels, "max_tokens": args.max_tokens,
        "qwen_nf4": args.qwen_nf4 and spec.backend == "qwen", "code_sha256": code.hexdigest(),
        "precision": "NF4/FP16" if args.qwen_nf4 and spec.backend == "qwen" else (
            "BF16" if device == "cpu" and spec.backend == "qwen" and args.qwen_cpu_bf16
            else "FP32" if device == "cpu" or spec.backend == "paddle"
            else "BF16" if torch.cuda.is_bf16_supported() else "FP16"),
        "checkpoint_bytes": sum(item["size"] for asset in assets for item in asset["files"]),
    }


def evaluate(args, model_id, pages, output):
    import torch
    from tqdm import tqdm

    spec = MODELS[model_id]
    device = device_for(args.device)
    torch.set_num_threads(args.cpu_threads)
    configuration = run_config(args, spec, model_id, pages, device)
    payload = json.dumps(configuration, sort_keys=True)
    with closing(sqlite3.connect(output / f"{model_id}.sqlite")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, status TEXT NOT NULL, payload TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (payload,))
        if db.execute("SELECT payload FROM config WHERE id=1").fetchone()[0] != payload:
            raise ValueError(f"{model_id}: run settings differ. Choose a new --output directory.")

        statuses = dict(db.execute("SELECT id, status FROM results"))
        pending = [page for page in pages if statuses.get(page.key) is None or
                   (args.retry_errors and statuses[page.key] == "error")]
        if not pending:
            print(f"{model_id}: all selected pages already attempted", flush=True)
            return all(status == "ok" or status == "invalid_gt" for status in statuses.values())
        started = perf_counter()
        predict = load_model(spec, args.checkpoints, device, args)
        print(f"{model_id}: loaded in {perf_counter()-started:.2f}s on {device}; {len(pending)} pages pending", flush=True)
        consecutive_errors = 0
        for page in tqdm(pending, desc=model_id, unit="page"):
            result = {"model_id": model_id, "sample_id": page.key, "region": page.region,
                      "occlusion_type": page.occlusion_type, "density_pct": page.density_pct,
                      "image": page.image.as_posix(), "gt": page.gt.as_posix()}
            try:
                reference = read_reference(page.gt)
                result["ground_truth"] = reference
                if normalize(reference):
                    started = perf_counter()
                    prediction = predict(page.image)
                    elapsed = perf_counter() - started
                    result.update(asdict(prediction), inference_sec=elapsed, status="ok",
                                  **score(reference, prediction.text))
                else:
                    result.update(status="invalid_gt", error="Empty ground truth after normalization")
                consecutive_errors = 0
            except Exception as exc:
                result.update(status="error", error=f"{type(exc).__name__}: {exc}")
                consecutive_errors += 1
                tqdm.write(f"{model_id} {page.key}: {result['error']}")
            with db:
                db.execute("INSERT OR REPLACE INTO results VALUES (?, ?, ?)",
                           (page.key, result["status"], json.dumps(result, ensure_ascii=False)))
            if consecutive_errors >= 3:
                break
        counts = dict(db.execute("SELECT status, COUNT(*) FROM results GROUP BY status"))
    print(f"{model_id}: {counts}; {sum(counts.values())}/{len(pages)} attempted", flush=True)
    return not counts.get("error") and sum(counts.values()) == len(pages)


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description="Evaluate pretrained models on aligned OPRB test pages")
    parser.add_argument("--mode", choices=("smoke", "pilot", "full"), default="smoke")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=CORE_MODELS)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=positive_int, default=4)
    parser.add_argument("--max-pixels", type=positive_int, default=1280 * 28 * 28)
    parser.add_argument("--max-tokens", type=positive_int, default=2048)
    parser.add_argument("--qwen-nf4", action="store_true")
    parser.add_argument("--qwen-cpu-bf16", action="store_true", help="Use BF16 for Qwen on CPU to reduce memory use")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if args.qwen_nf4 and args.qwen_cpu_bf16:
        parser.error("Choose at most one Qwen precision override")
    output = args.output or Path("runs") / args.mode
    output.mkdir(parents=True, exist_ok=True)
    pages = select_pages(collect_pages(args.data), args.mode, args.seed)
    failures = []
    for model_id in dict.fromkeys(args.models):
        try:
            if not evaluate(args, model_id, pages, output):
                failures.append(model_id)
        except Exception as exc:
            print(f"{model_id}: {type(exc).__name__}: {exc}", flush=True)
            failures.append(model_id)
    if failures:
        parser.exit(1, f"Incomplete or failed models: {', '.join(failures)}\n")


if __name__ == "__main__":
    main()
