import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from difflib import SequenceMatcher
import json
from pathlib import Path
import shutil
import sqlite3
from statistics import mean, median

from .data import metadata
from .metrics import normalize

METRICS = ("cer", "wer", "precision", "recall", "f1", "inference_sec")
GROUPS = {
    "overall": (), "region": ("region",), "type": ("occlusion_type",),
    "density": ("density_pct",), "region_type": ("region", "occlusion_type"),
    "region_density": ("region", "density_pct"),
    "region_type_density": ("region", "occlusion_type", "density_pct"),
}


def read_run(folder):
    configs, results = {}, {}
    for path in sorted(folder.glob("*.sqlite")):
        with closing(sqlite3.connect(path)) as db:
            config = json.loads(db.execute("SELECT payload FROM config WHERE id=1").fetchone()[0])
            model = config["model_id"]
            configs[model] = config
            results[model] = {key: json.loads(payload) for key, payload in db.execute("SELECT id, payload FROM results")}
    if not configs:
        raise ValueError(f"No benchmark databases in {folder}")
    signatures = {(config["dataset_revision"], config["selection"], tuple(config["page_ids"]),
                   config["max_pixels"], config["max_tokens"]) for config in configs.values()}
    if len(signatures) != 1:
        raise ValueError("Run databases must share the dataset, sample selection and budgets")
    return configs, results


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, attributes):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in attributes)].append(row)
    for key in sorted(groups, key=lambda group: tuple((part is None, part) for part in group)):
        selected = groups[key]
        ok = [row for row in selected if row["status"] == "ok"]
        status = Counter(row["status"] for row in selected)
        item = {**dict(zip(attributes, key)), "selected": len(selected), "successful": len(ok),
                "errors": status["error"], "pending": status["pending"], "invalid_gt": status["invalid_gt"],
                "possibly_truncated": sum(row.get("possibly_truncated") is True for row in ok),
                "truncation_observable": sum(row.get("possibly_truncated") is not None for row in ok),
                **{f"mean_{metric}": mean(row[metric] for row in ok) if ok else None for metric in METRICS}}
        if ok:
            item.update(corpus_cer=sum(row["char_edits"] for row in ok) / sum(row["ref_chars"] for row in ok),
                        corpus_wer=sum(row["word_edits"] for row in ok) / sum(row["ref_words"] for row in ok),
                        median_inference_sec=median(row["inference_sec"] for row in ok))
        yield item


def build_tables(configs, results):
    rows = {}
    for model, config in configs.items():
        rows[model] = []
        for key in config["page_ids"]:
            region, stem = key.split("/", 1)
            occlusion_type, density_pct = metadata(stem)
            page = {"model_id": model, "sample_id": key, "region": region, "occlusion_type": occlusion_type,
                    "density_pct": density_pct, "status": "pending"}
            rows[model].append(results[model].get(key, page))
    shared = set.intersection(*({row["sample_id"] for row in records if row["status"] == "ok"}
                                for records in rows.values()))
    tables = {}
    for name, attributes in GROUPS.items():
        tables[name] = []
        for model, records in rows.items():
            for scope, cohort in (("all_selected", records), ("common_success", [row for row in records
                                                                               if row["sample_id"] in shared])):
                tables[name].extend({"model_id": model, "scope": scope, **item} for item in summarize(cohort, attributes))
    return rows, tables


def examples(rows, tables):
    ranked = sorted((item for item in tables["overall"] if item["scope"] == "common_success"),
                    key=lambda item: item["mean_wer"])
    if not ranked:
        return []
    ok = [row for row in rows[ranked[0]["model_id"]] if row["status"] == "ok"]
    good = min(ok, key=lambda row: (row["wer"], row["cer"]))
    remaining = [row for row in ok if row is not good]
    selected = [("Lowest WER", good)]
    if remaining:
        poor = max(remaining, key=lambda row: (row["wer"], row["cer"]))
        selected.append(("Highest WER", poor))
        opposite = [row for row in remaining if row["region"] != poor["region"] and row is not poor]
        if opposite:
            selected.append(("High WER in the other region", max(opposite, key=lambda row: row["wer"])))
        elif len(remaining) > 1:
            selected.append(("Another page with high WER", max((row for row in remaining if row is not poor), key=lambda row: row["wer"])))
    output = []
    for label, row in selected:
        ref, hyp = normalize(row["ground_truth"]).split(), normalize(row["text"]).split()
        spans = SequenceMatcher(None, ref[:2000], hyp[:2000], autojunk=False).get_opcodes()
        change = next((span for span in spans if span[0] != "equal"), None)
        if change and label != "Lowest WER":
            operation, i, j, k, end = change
            ref_excerpt = " ".join(ref[max(i - 4, 0):min(j + 4, i + 18)])
            hyp_excerpt = " ".join(hyp[max(k - 4, 0):min(end + 4, k + 18)])
            observation = {"replace": "The first differing span contains substitutions or a reading-order change.",
                           "delete": "The prediction omits the first differing reference span.",
                           "insert": "The prediction adds words at the first differing span."}[operation]
        else:
            ref_excerpt, hyp_excerpt = " ".join(ref[:18]), " ".join(hyp[:18])
            observation = "The first words match." if ref[:18] == hyp[:18] else "Compare the opening words with the reference."
        output.append({key: row[key] for key in ("model_id", "sample_id", "region", "occlusion_type", "density_pct", "wer")}
                      | {"label": label, "reference_excerpt": ref_excerpt, "prediction_excerpt": hyp_excerpt,
                         "observation": observation, "image": row["image"]})
    return output


def plots(folder, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    usable = [row for row in tables["region_density"] if row["scope"] == "common_success" and row["density_pct"] is not None]
    if usable:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
        for region, ax in zip(("text", "nontext"), axes):
            for model in sorted({row["model_id"] for row in usable}):
                cohort = sorted((row for row in usable if row["region"] == region and row["model_id"] == model),
                                key=lambda row: row["density_pct"])
                if cohort:
                    ax.plot([row["density_pct"] for row in cohort], [row["mean_wer"] for row in cohort], "o-", label=model)
            ax.set(title=region, xlabel="Occluded page area (%)", ylabel="Mean WER")
            if ax.lines:
                ax.legend(fontsize=8)
        fig.savefig(folder / "wer_by_region_density.png", dpi=160)
        plt.close(fig)

    overall = [row for row in tables["overall"] if row["scope"] == "common_success"]
    if overall:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for row in overall:
            ax.scatter(row["mean_inference_sec"], row["mean_wer"], label=row["model_id"])
        ax.set(xlabel="Mean seconds per page", ylabel="Mean WER", xscale="log")
        ax.legend(fontsize=8)
        fig.savefig(folder / "accuracy_latency.png", dpi=160)
        plt.close(fig)

    by_type = [row for row in tables["region_type"] if row["scope"] == "common_success"]
    if by_type:
        models = sorted({row["model_id"] for row in by_type})
        classes = sorted({(row["region"], row["occlusion_type"]) for row in by_type})
        values = {(row["model_id"], row["region"], row["occlusion_type"]): row["mean_wer"] for row in by_type}
        matrix = np.array([[values.get((model, *category), np.nan) for model in models] for category in classes])
        fig, ax = plt.subplots(figsize=(max(7, len(models) * 1.15), max(3, len(classes) * 0.42)), layout="constrained")
        color = ax.imshow(matrix, aspect="auto", cmap="viridis")
        for row, col in zip(*np.where(np.isfinite(matrix))):
            normalized = color.norm(matrix[row, col])
            ax.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center",
                    color="white" if normalized < 0.55 else "black", fontsize=8)
        ax.set_xticks(range(len(models)), models, rotation=28, ha="right")
        ax.set_yticks(range(len(classes)), [f"{region} / {kind}" for region, kind in classes])
        fig.colorbar(color, ax=ax, label="Mean WER")
        fig.savefig(folder / "wer_by_region_type.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Export OPRB CSV tables, plots and a short PDF report")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    configs, results = read_run(args.run)
    rows, tables = build_tables(configs, results)
    folder = args.run / "export"
    folder.mkdir(exist_ok=True)
    write_csv(folder / "per_image.csv", [row for values in rows.values() for row in values])
    for name, values in tables.items():
        write_csv(folder / f"summary_{name}.csv", values)
    cases = examples(rows, tables)
    (folder / "run_config.json").write_text(json.dumps(configs, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(folder / "qualitative_examples.csv", cases)
    plots(folder, tables)
    from .pdf import write_pdf

    write_pdf(folder / "report.pdf", configs, tables, cases)
    shutil.make_archive(str(args.run / "results"), "zip", root_dir=folder)
    print(f"Exported {folder} and {args.run / 'results.zip'}")


if __name__ == "__main__":
    main()
