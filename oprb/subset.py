import argparse
import json
from pathlib import Path

from .benchmark import evaluate
from .config import DATASET_REVISION
from .data import collect_pages

SELECTION = "subset1000"
PAGE_COUNT = 1000
MANIFEST = Path("subsets/oprb-1000.json")


def selected_pages(data, manifest=MANIFEST):
    selection = json.loads(manifest.read_text(encoding="utf-8"))
    ids = selection["page_ids"]
    if (selection["dataset_revision"] != DATASET_REVISION or selection["seed"] != 42
            or len(ids) != PAGE_COUNT or len(set(ids)) != PAGE_COUNT):
        raise ValueError(f"Invalid fixed OPRB subset: {manifest}")
    pages = {page.key: page for page in collect_pages(data)}
    if missing := set(ids) - pages.keys():
        raise ValueError(f"Missing {len(missing)} selected pages from {data}")
    return [pages[key] for key in ids]


def main():
    parser = argparse.ArgumentParser(description="Evaluate the fixed 1,000-page OPRB test subset")
    parser.add_argument("--models", choices=("qwen25", "glm"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.set_defaults(mode=SELECTION, device="cuda", seed=42, cpu_threads=4,
                        max_pixels=1003520, max_tokens=2048, retry_errors=True,
                        qwen_nf4=False, qwen_cpu_bf16=False)
    args = parser.parse_args()
    pages = selected_pages(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    if not evaluate(args, args.models, pages, args.output):
        parser.exit(1, f"Incomplete or failed model: {args.models}\n")


if __name__ == "__main__":
    main()
