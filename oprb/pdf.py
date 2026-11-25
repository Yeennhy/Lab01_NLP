from collections import Counter

from fpdf import FPDF

from .data import metadata


def write_pdf(path, configs, tables, examples):
    pdf = FPDF(format="A4")
    pdf.core_fonts_encoding = "cp1252"
    pdf.set_margins(16, 15, 16)
    pdf.set_auto_page_break(False)
    pdf.set_title("OCR robustness on occluded OPRB pages")
    first = next(iter(configs.values()))
    mode = first["selection"]
    ids = first["page_ids"]
    region_counts = Counter(key.split("/", 1)[0] for key in ids)
    types = Counter(metadata(key.split("/", 1)[1])[0] for key in ids)
    densities = Counter(metadata(key.split("/", 1)[1])[1] for key in ids)

    def line(value, size=10):
        value = str(value).encode("cp1252", errors="replace").decode("cp1252")
        pdf.set_font("Helvetica", size=size)
        pdf.multi_cell(0, 4.8, value, new_x="LMARGIN", new_y="NEXT")

    def heading(value):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 7, value, new_x="LMARGIN", new_y="NEXT")

    def next_page(label):
        pdf.add_page()
        pdf.set_text_color(38, 73, 100)
        line(f"OPRB  |  {mode.upper()}  |  {label}", 10)
        pdf.set_text_color(22, 28, 35)

    def cell(value):
        return f"{value:.3f}" if value is not None else "--"

    next_page("METHOD")
    heading("1. Introduction")
    line("This experiment measures how pretrained OCR and vision-language models transcribe occluded English document pages. Each model receives the same occluded page image. Clean token annotations are used for evaluation. All inference is zero-shot.")
    heading("2. Dataset Statistics")
    line(f"OPRB test contains 9,000 pages (6,000 text and 3,000 nontext). This {mode} run selects {len(ids):,} pages ({region_counts['text']:,} text and {region_counts['nontext']:,} nontext).")
    line("Selected types: " + ", ".join(f"{kind} {count:,}" for kind, count in sorted(types.items())) + ".")
    labeled = sorted((density, count) for density, count in densities.items() if density is not None)
    line("Selected density: " + (", ".join(f"{density:g}% ({count:,})" for density, count in labeled) or "unavailable")
         + f". Density is unavailable for {densities[None]:,} selected pages.")
    line("Source: https://huggingface.co/datasets/kpurkayastha/OPRB", 9)
    heading("3. Model Descriptions")
    line(f"Shared pre-resize cap {first['max_pixels']:,} pixels. Generative budget {first['max_tokens']:,} tokens per page or per layout block. Each processor applies its own internal image transforms.")
    for cfg in configs.values():
        spec = cfg["model"]
        family = {"qwen": "general-purpose VLM", "lighton": "document OCR VLM", "got": "compact end-to-end OCR VLM",
                  "glm": "OCR VLM using a text recognition prompt", "paddle": "text detection + recognition",
                  "paddle_vl": "layout detection + element OCR VLM"}[spec["backend"]]
        line(f"{spec['name']} ({spec['size']}, {cfg['checkpoint_bytes']/1e6:.0f} MB): {family}, {cfg['device'].upper()} / {cfg['precision']}.", 9)
    for device, hardware in sorted({(cfg["device"], cfg["hardware"]) for cfg in configs.values()}):
        line(f"Hardware ({device}): {hardware or 'not reported by the OS' }.", 9)

    next_page("QUANTITATIVE RESULTS")
    heading("4. Experimental Results")
    line("CER and WER are mean per-page edit rates. Precision, recall and F1 use multiset word overlap. Seconds per page include image loading, preprocessing, model inference and decoding after model load.", 9)
    common = [row for row in tables["overall"] if row["scope"] == "common_success"]
    all_rows = [row for row in tables["overall"] if row["scope"] == "all_selected"]
    comparison = common or all_rows
    line(f"Common successful cohort: {common[0]['successful'] if common else 0:,} pages. Coverage below is successful / selected per model.", 9)
    columns = [("Model", 34), ("Coverage", 30), ("CER", 16), ("WER", 16), ("P", 14), ("R", 14), ("F1", 14), ("s/page", 20)]
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 9)
    for title, width in columns:
        pdf.cell(width, 6, title, border="B")
    pdf.ln(6)
    for row in comparison:
        coverage = next(item for item in all_rows if item["model_id"] == row["model_id"])
        values = [row["model_id"], f"{coverage['successful']}/{coverage['selected']}",
                  *(cell(row[f"mean_{key}"]) for key in ("cer", "wer", "precision", "recall", "f1", "inference_sec"))]
        pdf.set_font("Helvetica", size=9)
        for value, (_, width) in zip(values, columns):
            pdf.cell(width, 5, value)
        pdf.ln(5)
    if common:
        heading("Region, type and density")
        for row in common:
            model = row["model_id"]
            grouped = {name: [item for item in tables[name] if item["model_id"] == model and item["scope"] == "common_success"]
                       for name in ("region", "type", "density")}
            region = ", ".join(f"{item['region']} {cell(item['mean_wer'])}" for item in grouped["region"])
            worst = max(grouped["type"], key=lambda item: item["mean_wer"])
            density = ", ".join(f"{item['density_pct']:g}% {cell(item['mean_wer'])}" for item in grouped["density"] if item["density_pct"] is not None)
            line(f"{model} WER: {region}. Highest by type: {worst['occlusion_type']} {cell(worst['mean_wer'])}."
                 + (f" By labeled density: {density}." if density else ""), 9)
        line("Per-group coverage and region x type x density tables are available in the CSV exports. Differences across groups can also reflect document content and reading order.", 8)
    if mode != "full":
        line("Partial evaluation. Use the full test set to draw comparative conclusions.", 9)
    heatmap = path.with_name("wer_by_region_type.png")
    if common and heatmap.is_file():
        pdf.ln(4)
        pdf.image(heatmap, x=16, w=150)
    if pdf.get_y() > 280:
        raise RuntimeError("Quantitative results exceed the available page space")

    next_page("QUALITATIVE RESULTS")
    heading("Qualitative examples")
    if not examples:
        line("Examples will appear once the selected models have successful predictions on the same pages.")
    for example in examples:
        density = "unavailable" if example["density_pct"] is None else f"{example['density_pct']:g}%"
        line(f"{example['label']} | {example['model_id']} | {example['region']} / {example['occlusion_type']} / {density} | WER {example['wer']:.3f}", 9)
        line(f"Reference: {example['reference_excerpt']}", 9)
        line(f"Prediction: {example['prediction_excerpt']}", 9)
        line(example["observation"], 9)
        pdf.ln(3)
    heading("5. Conclusion")
    if common and mode == "full" and min(row["successful"] for row in common) == len(ids):
        best = min(common, key=lambda row: row["mean_wer"])
        fastest = min(common, key=lambda row: row["mean_inference_sec"])
        line(f"{best['model_id']} has the lowest mean WER ({best['mean_wer']:.3f}). {fastest['model_id']} is fastest ({fastest['mean_inference_sec']:.3f} s/page) in the measured configurations. Consider latency and checkpoint size alongside OCR accuracy.")
    else:
        line("The current results describe the evaluated pages and configurations. A complete test run with matched page coverage is needed to select the final model.")
    line("Clean-page references include hidden words, so a faithful visible transcript can incur omissions. DocBank token order, page resizing, model-specific preprocessing and output caps may also influence error rates.", 9)
    if pdf.get_y() > 280:
        raise RuntimeError("Report exceeds the available page space")
    pdf.output(path)
