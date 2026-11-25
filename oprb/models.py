from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class Prediction:
    text: str
    width: int | None = None
    height: int | None = None
    generated_tokens: int | None = None
    possibly_truncated: bool | None = None


def device_for(requested):
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but this PyTorch runtime has no usable CUDA device")
    return requested


def image_from(path, max_pixels):
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.width * image.height > max_pixels:
        scale = (max_pixels / (image.width * image.height)) ** 0.5
        image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                             Image.Resampling.LANCZOS)
    return image


def load_transformer(spec, folder, device, args):
    import torch
    from transformers import (
        AutoProcessor, GlmOcrForConditionalGeneration, GotOcr2ForConditionalGeneration,
        LightOnOcrForConditionalGeneration, LightOnOcrProcessor, Qwen2_5_VLForConditionalGeneration,
    )

    classes = {"qwen": Qwen2_5_VLForConditionalGeneration, "got": GotOcr2ForConditionalGeneration,
               "lighton": LightOnOcrForConditionalGeneration, "glm": GlmOcrForConditionalGeneration}
    precision = torch.float32
    if device == "cuda":
        precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif spec.backend == "qwen" and args.qwen_cpu_bf16:
        precision = torch.bfloat16
    kwargs = {"dtype": precision, "local_files_only": True}
    if spec.backend == "qwen" and args.qwen_nf4:
        from transformers import BitsAndBytesConfig

        if device != "cuda":
            raise ValueError("--qwen-nf4 requires a CUDA runtime")
        precision = torch.float16
        kwargs.update(dtype=precision, device_map={"": device}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=precision,
        ))
    if spec.backend == "lighton":
        processor = LightOnOcrProcessor.from_pretrained(folder, local_files_only=True, fix_mistral_regex=True)
    else:
        processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = classes[spec.backend].from_pretrained(folder, **kwargs)
    if "device_map" not in kwargs:
        model.to(device)
    model.eval()

    @torch.inference_mode()
    def predict(image_path):
        image = image_from(image_path, args.max_pixels)
        if spec.backend == "got":
            inputs = processor(images=image, return_tensors="pt")
        else:
            content = [{"type": "image", "image": image}]
            if spec.prompt:
                content.append({"type": "text", "text": spec.prompt})
            inputs = processor.apply_chat_template([{"role": "user", "content": content}],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inputs = {key: value.to(device=device, dtype=precision) if value.is_floating_point()
                  else value.to(device) for key, value in inputs.items()}
        output = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False)
        tokens = output[0, inputs["input_ids"].shape[1]:]
        text = processor.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        if device == "cuda":
            torch.cuda.synchronize()
        return Prediction(text, image.width, image.height, len(tokens), len(tokens) >= args.max_tokens)

    return predict


def load_paddle(spec, folders, device, args):
    import numpy as np

    paddle_device = "gpu:0" if device == "cuda" else "cpu"
    if spec.backend == "paddle":
        from paddleocr import PaddleOCR

        detector, recognizer = spec.assets
        engine = PaddleOCR(text_detection_model_name=detector.folder.removesuffix("_onnx"), text_detection_model_dir=str(folders[0]),
                           text_recognition_model_name=recognizer.folder.removesuffix("_onnx"), text_recognition_model_dir=str(folders[1]),
                           use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
                           device=paddle_device, engine="onnxruntime",
                           engine_config={"intra_op_num_threads": args.cpu_threads, "inter_op_num_threads": 1,
                                          "log_severity_level": 3})

        def texts(image):
            return next(iter(engine.predict(image)))["rec_texts"]
    else:
        import torch
        from paddleocr import PaddleOCRVL

        dtype = "float32" if device == "cpu" else "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        engine = PaddleOCRVL(pipeline_version="v1.6", engine="transformers",
                             engine_config={"trust_remote_code": False, "dtype": dtype},
                             layout_detection_model_dir=str(folders[1]),
                             vl_rec_model_dir=str(folders[0]), device=paddle_device, use_layout_detection=True,
                             use_doc_orientation_classify=False, use_doc_unwarping=False, use_chart_recognition=False,
                             use_queues=False)

        def texts(image):
            page = next(iter(engine.predict(image, max_new_tokens=args.max_tokens)))
            return [block["block_content"] for block in page.json["res"]["parsing_res_list"] if block["block_content"]]

    def predict(image_path):
        image = image_from(image_path, args.max_pixels)
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        return Prediction("\n".join(texts(bgr)), image.width, image.height)

    return predict


def load_model(spec, checkpoints, device, args):
    folders = [Path(checkpoints) / asset.folder for asset in spec.assets]
    if spec.backend in {"paddle", "paddle_vl"}:
        import os

        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(Path(".cache/paddlex").resolve()))
        return load_paddle(spec, folders, device, args)
    return load_transformer(spec, folders[0], device, args)
