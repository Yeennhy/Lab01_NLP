from dataclasses import dataclass

DATASET = "kpurkayastha/OPRB"
DATASET_REVISION = "c7ab9fdf2bf33f297bba62e4842d3e5094d11ec2"
REGIONS = {"text": 6000, "nontext": 3000}
QWEN_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)


@dataclass(frozen=True)
class Asset:
    repo: str
    files: tuple[str, ...]

    @property
    def folder(self):
        return self.repo.split("/")[-1]


@dataclass(frozen=True)
class Model:
    name: str
    backend: str
    assets: tuple[Asset, ...]
    size: str
    prompt: str | None = None


def hf(repo, *extra_files):
    return Asset(repo, ("*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", *extra_files))


def onnx(name):
    return Asset(f"PaddlePaddle/{name}_onnx", ("inference.onnx", "inference.yml"))


def paddle_ocr(name, variant, size):
    return Model(name, "paddle", (onnx(f"{variant}_det"), onnx(f"{variant}_rec")), size)


MODELS = {
    "qwen25": Model("Qwen2.5-VL-3B-Instruct", "qwen", (hf("Qwen/Qwen2.5-VL-3B-Instruct"),), "3B-class", QWEN_PROMPT),
    "lighton": Model("LightOnOCR-2-1B", "lighton", (hf("lightonai/LightOnOCR-2-1B"),), "1B"),
    "got": Model("GOT-OCR 2.0", "got", (hf("stepfun-ai/GOT-OCR-2.0-hf"),), "580M"),
    "pp5-mobile": paddle_ocr("PP-OCRv5 Mobile", "PP-OCRv5_mobile", "Mobile"),
    "pp6-small": paddle_ocr("PP-OCRv6 Small", "PP-OCRv6_small", "7.7M"),
    "glm": Model("GLM-OCR", "glm", (hf("zai-org/GLM-OCR"),), "0.9B", "Text Recognition:"),
    "pp6-medium": paddle_ocr("PP-OCRv6 Medium", "PP-OCRv6_medium", "34.5M"),
    "paddle-vl": Model("PaddleOCR-VL-1.6", "paddle_vl", (hf("PaddlePaddle/PaddleOCR-VL-1.6", "inference.yml"),
                                                         hf("PaddlePaddle/PP-DocLayoutV3_safetensors", "inference.yml")), "0.9B + layout"),
}

CORE_MODELS = tuple(MODELS)[:6]
