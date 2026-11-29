from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys


def run(command, directory):
    with subprocess.Popen(command, cwd=directory, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def main(project=None):
    project = Path(project).resolve() if project is not None else Path(__file__).resolve().parent
    if not (project / "oprb/benchmark.py").is_file():
        raise FileNotFoundError(f"Không tìm thấy mã benchmark trong {project}.")
    output = project / "runs/pilot-cu128"
    environment = project / ".venv-cu128"
    python = environment / "bin/python"
    uv = shutil.which("uv")
    if not python.is_file():
        create = [uv, "venv", "--python", sys.executable] if uv else [sys.executable, "-m", "venv"]
        run([*create, str(environment)], project)

    install = [uv, "pip", "install", "--python", str(python)] if uv else [str(python), "-E", "-m", "pip", "install"]
    cuda_index = "https://download.pytorch.org/whl/cu128"
    torch_pair = ("torch==2.11.0+cu128", "torchvision==0.26.0+cu128")
    constraints = environment / "pytorch-constraints.txt"
    constraints.write_text("\n".join(torch_pair) + "\n", encoding="utf-8")
    run([*install, "--index-url", cuda_index, *torch_pair], project)
    run([*install, "--constraint", str(constraints), "-r", "requirements/base.txt", "transformers==5.17.0",
         "accelerate==1.15.0", "sentencepiece>=0.2.0,<1"], project)

    gpu_probe = """
import torch
import torchvision
from transformers import AutoProcessor, LightOnOcrProcessor, LightOnOcrForConditionalGeneration
if not torch.cuda.is_available():
    raise SystemExit('Chọn GPU bằng nút chỉ cấu hình ở trên cùng của molab rồi chạy lại.')
torch.ones(1, device='cuda').add_(1)
torch.cuda.synchronize()
print('GPU:', torch.cuda.get_device_name(0))
print('PyTorch:', torch.__version__, '| torchvision:', torchvision.__version__, '| CUDA:', torch.version.cuda)
print('Imports OK')
"""
    runtime = [str(python), "-E", "-u"]
    run([*runtime, "-c", gpu_probe], project)
    run([*runtime, "-m", "oprb.download", "dataset"], project)
    run([*runtime, "-m", "oprb.download", "models", "--models", "lighton"], project)

    benchmark = """
from functools import partial
import runpy
import torch
torch.cuda.is_bf16_supported = partial(torch.cuda.is_bf16_supported, including_emulation=False)
print('Precision:', 'BF16' if torch.cuda.is_bf16_supported() else 'FP16', flush=True)
runpy.run_module('oprb.benchmark', run_name='__main__')
"""
    run([*runtime, "-c", benchmark, "--mode", "pilot", "--models", "lighton",
         "--device", "cuda", "--seed", "42", "--max-pixels", "1003520", "--max-tokens", "2048",
         "--output", str(output), "--retry-errors"], project)

    db = output / "lighton.sqlite"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM results WHERE status='ok'").fetchone()[0]
    if count != 84:
        raise RuntimeError(f"Pilot mới hoàn thành {count}/84 trang. File hiện có ở {db}.")
    print(f"LightOnOCR hoàn thành {count}/84 trang. Kết quả ở {db}.", flush=True)


if __name__ == "__main__":
    main()
