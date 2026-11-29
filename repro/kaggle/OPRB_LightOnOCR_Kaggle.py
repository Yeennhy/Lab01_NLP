from contextlib import closing
from pathlib import Path
import os
import sqlite3
import subprocess
import sys

from IPython.display import FileLink, display

input_dir = Path("/kaggle/input")
working = Path("/kaggle/working")
scratch = Path("/tmp/oprb-lighton")
output = working / "runs/pilot"
sources = [file.parent.parent for file in input_dir.rglob("oprb/benchmark.py")
           if (file.parent.parent / "requirements/base.txt").is_file()]
if len(sources) != 1:
    raise RuntimeError(f"Cần đúng một Kaggle Input chứa oprb/ và requirements/: {sources}")
source = sources[0]
print(f"OPRB input: {source}", flush=True)

scratch.mkdir(parents=True, exist_ok=True)
output.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(source), os.environ.get("PYTHONPATH")))))


def run(*args):
    subprocess.run([sys.executable, "-u", *args], cwd=scratch, env=env, check=True)


run("-c", "import torch, torchvision; assert torch.cuda.is_available(), "
    "'Chọn GPU trong Kaggle Settings'; print('GPU:', torch.cuda.get_device_name(0))")
run("-m", "pip", "install", "-q", "-r", str(source / "requirements/base.txt"),
    "transformers==5.17.0", "accelerate==1.15.0", "sentencepiece>=0.2.0,<1")
run("-m", "oprb.download", "dataset")
run("-m", "oprb.download", "models", "--models", "lighton")

run("-c", """
import runpy
from functools import partial
import torch

# Use native BF16 where available. Otherwise the runner selects FP16.
torch.cuda.is_bf16_supported = partial(torch.cuda.is_bf16_supported, including_emulation=False)
print('Precision:', 'BF16' if torch.cuda.is_bf16_supported() else 'FP16', flush=True)
runpy.run_module('oprb.benchmark', run_name='__main__')
""", "--mode", "pilot", "--models", "lighton", "--device", "cuda",
    "--seed", "42", "--max-pixels", "1003520", "--max-tokens", "2048",
    "--output", str(output), "--retry-errors")

db = output / "lighton.sqlite"
with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
    count = conn.execute("SELECT COUNT(*) FROM results WHERE status='ok'").fetchone()[0]
if count != 84:
    raise RuntimeError(f"Pilot mới hoàn thành {count}/84 trang. Kết quả hiện có nằm ở {db}.")
print(f"LightOnOCR hoàn thành {count}/84 trang. File kết quả ở {db}.")
os.chdir(working)
display(FileLink(db.relative_to(working).as_posix()))
