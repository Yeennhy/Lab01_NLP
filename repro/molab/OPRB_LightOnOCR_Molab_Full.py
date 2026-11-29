import json
import os
import runpy
import shutil
import signal
import sqlite3
import subprocess
import sys
from contextlib import closing
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic
from zipfile import ZipFile


FULL_PAGES = 9000
PAGE_COUNTS = {"full": FULL_PAGES, "subset1000": 1000}
MAX_PIXELS = 1003520
MAX_TOKENS = 2048
TORCH_PAIR = ("torch==2.11.0+cu128", "torchvision==0.26.0+cu128")
BASE_REQUIREMENTS = "requirements/base.txt"
PROJECT_FILES = (
    "oprb/__init__.py", "oprb/benchmark.py", "oprb/config.py", "oprb/data.py",
    "oprb/download.py", "oprb/metrics.py", "oprb/models.py", "oprb/pdf.py", "oprb/report.py",
    BASE_REQUIREMENTS,
)
MODEL_ASSETS = {
    "lighton": "checkpoints/LightOnOCR-2-1B/asset.json",
    "qwen25": "checkpoints/Qwen2.5-VL-3B-Instruct/asset.json",
    "glm": "checkpoints/GLM-OCR/asset.json",
}
PILOT_REVISIONS = {
    "qwen25": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "glm": "2e85a62840ccac27daa451df36c736c4636b8628",
}
SUBSET_FILES = ("oprb/subset.py", "subsets/oprb-1000.json")
SUBSET_BUNDLE = "oprb-molab-gpu1000-drive.zip"
SUBSET_IDS_SHA256 = "5b211e7c56bccf7c70effc1f63cff39218c6f5846de9942488300ffa658028dd"

GPU_PROBE = """
import torch
import torchvision
from transformers import GlmOcrForConditionalGeneration, LightOnOcrForConditionalGeneration, LightOnOcrProcessor, Qwen2_5_VLForConditionalGeneration
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("Chọn GPU RTX PRO 6000 trong phần cấu hình molab.")
torch.ones(1, device="cuda").add_(1)
torch.cuda.synchronize()
free, total = torch.cuda.mem_get_info()
print(f"{torch.cuda.get_device_name()} | BF16 | VRAM trống {free / 2**30:.1f}/{total / 2**30:.1f} GiB")
"""


def prepare_project(root, project, model_id="lighton", selection="full"):
    required = (*PROJECT_FILES, MODEL_ASSETS[model_id])
    if selection == "subset1000":
        required += SUBSET_FILES
    missing = [name for name in required if not (project / name).is_file()]
    if not missing:
        return
    if selection == "subset1000":
        model_bundle = SUBSET_BUNDLE
    else:
        model_bundle = "oprb-molab-qwen25.zip" if model_id == "qwen25" else "oprb-molab-lighton-drive.zip"
    bundles = (model_bundle, "oprb-molab-cu128.zip", "oprb-molab-source.zip")
    for filename in bundles:
        archive = root / filename
        if not archive.is_file():
            continue
        with ZipFile(archive) as source:
            available = set(source.namelist())
            restored = [name for name in missing if name in available]
            for name in restored:
                source.extract(name, project)
        if restored:
            print(f"Đã khôi phục từ {filename}: {', '.join(restored)}", flush=True)
        missing = [name for name in missing if name not in restored]
        if not missing:
            return
    raise FileNotFoundError(
        f"Thiếu {', '.join(missing)}. Upload {bundles[0]} vào Files cạnh notebook.py."
    )


def run_setup(command, project):
    with subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def prepare_runtime(project):
    environment = project / ".venv-cu128"
    python = environment / "bin/python"
    uv = shutil.which("uv")
    runtime = [str(python), "-E", "-u"]
    try:
        python_works = python.is_file() and subprocess.run(
            [*runtime, "-c", "pass"], cwd=project, capture_output=True
        ).returncode == 0
    except OSError:
        python_works = False
    if not python_works:
        if environment.exists() or environment.is_symlink():
            archive = Path(mkdtemp(prefix=".venv-cu128-incomplete-", dir=project)) / environment.name
            environment.rename(archive)
            print(f"Đã chuyển môi trường Python cũ sang {archive.relative_to(project)}.", flush=True)
        create = [uv, "venv", "--python", sys.executable] if uv else [sys.executable, "-m", "venv"]
        run_setup([*create, str(environment)], project)

    # Test imports in a fresh subprocess so the notebook kernel holds no CUDA tensors.
    imports = "import torch, torchvision; from transformers import LightOnOcrProcessor"
    if subprocess.run([*runtime, "-c", imports], cwd=project, capture_output=True).returncode:
        install = [uv, "pip", "install", "--python", str(python)] if uv else [*runtime, "-m", "pip", "install"]
        run_setup([*install, "--index-url", "https://download.pytorch.org/whl/cu128", *TORCH_PAIR], project)
        constraints = environment / "pytorch-constraints.txt"
        constraints.write_text("\n".join(TORCH_PAIR) + "\n", encoding="utf-8")
        run_setup([*install, "--constraint", str(constraints), "-r", str(project / BASE_REQUIREMENTS),
                   "transformers==5.17.0", "accelerate==1.15.0", "sentencepiece>=0.2.0,<1"], project)
    run_setup([*runtime, "-c", GPU_PROBE], project)
    return runtime


def inspect_checkpoint(connection, model_id="lighton", selection="full"):
    _, counts = checkpoint_state(connection, model_id, selection)
    return counts


def checkpoint_state(connection, model_id, selection="full"):
    config = json.loads(connection.execute("SELECT payload FROM config WHERE id=1").fetchone()[0])
    if (config["model_id"], config["selection"], len(config["page_ids"]),
        config["seed"], config["max_pixels"], config["max_tokens"]) != (
            model_id, selection, PAGE_COUNTS[selection], 42, MAX_PIXELS, MAX_TOKENS
        ):
        raise ValueError(f"Checkpoint phải là lượt {selection} {model_id} với đúng seed, ảnh và token.")
    if selection == "subset1000":
        digest = sha256("\n".join(config["page_ids"]).encode("utf-8")).hexdigest()
        if digest != SUBSET_IDS_SHA256:
            raise ValueError("Checkpoint dùng danh sách 1.000 trang khác với manifest của dự án.")
    return config, dict(connection.execute("SELECT status, COUNT(*) FROM results GROUP BY status"))


def copy_checkpoint(source, destination, model_id="lighton", selection="full"):
    temporary = destination.with_suffix(".sqlite.tmp")
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=5)) as reader:
            with closing(sqlite3.connect(temporary)) as snapshot:
                reader.backup(snapshot)
                counts = inspect_checkpoint(snapshot, model_id, selection)
                if snapshot.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError(f"Checkpoint lỗi: {source}")
        temporary.replace(destination)
        return counts
    finally:
        temporary.unlink(missing_ok=True)


class DriveCheckpoint:
    def __init__(self, filesystem, folder, model_id, selection="full"):
        self.filesystem = filesystem
        self.selection = selection
        folder = folder.strip("/")
        filesystem.makedirs(folder, exist_ok=True)
        self.paths = [f"{folder}/{model_id}-{selection}-{slot}.sqlite" for slot in ("a", "b")]
        self.slot = 0
        self.saved_pages = 0

    def restore(self, database, counts, model_id):
        with TemporaryDirectory(dir=database.parent) as directory:
            valid = []
            for slot, remote in enumerate(self.paths):
                snapshot = Path(directory) / Path(remote).name
                try:
                    with self.filesystem.open(remote, "rb") as source, snapshot.open("wb") as target:
                        shutil.copyfileobj(source, target)
                except FileNotFoundError:
                    continue
                try:
                    with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as connection:
                        saved = inspect_checkpoint(connection, model_id, self.selection)
                        if connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                            raise ValueError("SQLite không toàn vẹn")
                except (sqlite3.Error, ValueError, TypeError) as exc:
                    print(f"Không đọc được checkpoint Drive {remote}: {exc}", flush=True)
                    continue
                valid.append((saved.get("ok", 0), slot, snapshot))
            if valid:
                self.saved_pages, latest_slot, snapshot = max(valid)
                self.slot = 1 - latest_slot
                previous_pages = counts.get("ok", 0)
                counts = restore_checkpoint(database, snapshot, model_id, self.selection)
                if counts.get("ok", 0) > previous_pages:
                    print(f"Khôi phục từ Google Drive: {counts.get('ok', 0)}/{PAGE_COUNTS[self.selection]} trang.", flush=True)
            return counts

    def publish(self, snapshot, pages):
        if pages <= self.saved_pages:
            return
        remote = self.paths[self.slot]
        with snapshot.open("rb") as source, self.filesystem.open(remote, "wb") as target:
            shutil.copyfileobj(source, target)
        with snapshot.open("rb") as source, self.filesystem.open(remote, "rb") as saved:
            if file_digest(source, "sha256").digest() != file_digest(saved, "sha256").digest():
                raise OSError(f"Bản sao Drive chưa khớp: {remote}")
        self.saved_pages = pages
        self.slot = 1 - self.slot
        print(f"Google Drive đã lưu và xác minh {pages}/{PAGE_COUNTS[self.selection]} trang: {remote}", flush=True)


def stop_child(process):
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_benchmark(project, runtime, database, backup, minutes, model_id="lighton", mirror=None,
                  selection="full"):
    env = os.environ.copy()
    env.pop("PYTORCH_ALLOC_CONF", None)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TQDM_DISABLE"] = "1"
    log_file = database.with_suffix(".log")
    command = [*runtime, str(Path(__file__).resolve()), "--benchmark"]
    if selection == "subset1000":
        command.append("--subset1000")
    else:
        command += ["--mode", "full", "--device", "cuda", "--seed", "42",
                    "--max-pixels", str(MAX_PIXELS), "--max-tokens", str(MAX_TOKENS), "--retry-errors"]
    command += ["--models", model_id, "--output", str(database.parent)]

    # Only count time spent on this benchmark process.
    deadline = monotonic() + minutes * 60
    next_backup = monotonic() + 300

    def save(ending=False):
        counts = copy_checkpoint(database, backup, model_id, selection)
        pages = counts.get("ok", 0)
        print(f"{'Đã lưu' if ending else 'Checkpoint lưu'} {pages}/{PAGE_COUNTS[selection]} trang: {backup}", flush=True)
        if mirror is not None:
            try:
                mirror.publish(backup, pages)
            except Exception as exc:
                print(f"Sao lưu Google Drive lỗi, bản SQLite vẫn có tại {backup}: {exc}", flush=True)

    with log_file.open("w", encoding="utf-8") as writer, log_file.open(encoding="utf-8", errors="replace") as reader:
        process = subprocess.Popen(command, cwd=project, env=env, stdout=writer,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None and monotonic() < deadline:
                try:
                    process.wait(timeout=min(30, max(0, deadline - monotonic())))
                except subprocess.TimeoutExpired:
                    pass
                output = reader.read()
                if output:
                    print(output, end="", flush=True)
                if database.is_file() and monotonic() >= next_backup:
                    save()
                    next_backup = monotonic() + 300
            if process.poll() is None:
                print("Hết thời lượng đợt này. Đang lưu checkpoint.", flush=True)
        finally:
            stop_child(process)
            output = reader.read()
            if output:
                print(output, end="", flush=True)
            if database.is_file():
                save(ending=True)
    if not backup.is_file():
        raise RuntimeError(f"Benchmark chưa tạo checkpoint. Xem log {log_file}.")
    if process.returncode not in (0, 130, -signal.SIGINT):
        print(f"Benchmark dừng với mã {process.returncode}. Xem log {log_file}.", flush=True)
    return backup


def restore_checkpoint(database, backup, model_id, selection="full"):
    state = None
    if database.is_file():
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            state = checkpoint_state(db, model_id, selection)
    if not backup.is_file():
        return state[1] if state is not None else {}
    if state is not None:
        with closing(sqlite3.connect(backup.as_uri() + "?mode=ro", uri=True)) as db:
            incoming_config, incoming = checkpoint_state(db, model_id, selection)
        config, counts = state
        if config != incoming_config:
            raise ValueError(f"{backup.name} và {database.name} có cấu hình khác nhau.")
        if incoming.get("ok", 0) <= counts.get("ok", 0):
            return counts
    counts = copy_checkpoint(backup, database, model_id, selection)
    print(f"Khôi phục {counts.get('ok', 0)}/{PAGE_COUNTS[selection]} trang từ {backup.name}", flush=True)
    return counts


def run_round(minutes=10, root=Path("/marimo"), model_id="lighton", require_checkpoint=False,
              drive=None, drive_folder="OPRB-checkpoints", selection="full"):
    import fcntl

    if minutes <= 0:
        raise ValueError("minutes phải lớn hơn 0.")
    if (model_id not in MODEL_ASSETS or selection not in PAGE_COUNTS
            or selection == "subset1000" and model_id not in PILOT_REVISIONS):
        raise ValueError(f"Cấu hình molab không hỗ trợ: {model_id}, {selection}")
    root = Path(root).resolve(strict=True)
    project = root / "oprb-molab"
    output = project / "runs" / f"{selection}-{model_id}"
    output.mkdir(parents=True, exist_ok=True)
    database = output / f"{model_id}.sqlite"
    backup = root / f"{model_id}-{selection}-resume.sqlite"
    with (output / "benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Một lượt {model_id} {selection} đang chạy trong notebook này.") from exc
        counts = restore_checkpoint(database, backup, model_id, selection)
        mirror = None
        if drive is not None:
            mirror = DriveCheckpoint(drive, drive_folder, model_id, selection)
            counts = mirror.restore(database, counts, model_id)
            if database.is_file():
                copy_checkpoint(database, backup, model_id, selection)
                mirror.publish(backup, counts.get("ok", 0))
        if require_checkpoint and not counts.get("ok"):
            raise FileNotFoundError(f"Upload checkpoint {backup.name} vào Files cạnh notebook.py để chạy tiếp.")
        print(f"{model_id}: đã lưu {counts.get('ok', 0)}/{PAGE_COUNTS[selection]} trang.", flush=True)
        if counts.get("ok") == PAGE_COUNTS[selection]:
            copy_checkpoint(database, backup, model_id, selection)
            return backup
        prepare_project(root, project, model_id, selection)
        if model_id in PILOT_REVISIONS:
            manifest = project / MODEL_ASSETS[model_id]
            revision = PILOT_REVISIONS[model_id]
            if json.loads(manifest.read_text(encoding="utf-8"))["revision"] != revision:
                raise ValueError(f"{manifest} khác revision pilot {revision}.")
        runtime = prepare_runtime(project)
        try:
            subprocess.run([*runtime, "-c",
                            "from pathlib import Path; from oprb.data import collect_pages; collect_pages(Path('data'))"],
                           cwd=project, check=True, capture_output=True)
        except subprocess.CalledProcessError:
            run_setup([*runtime, "-m", "oprb.download", "dataset"], project)
        run_setup([*runtime, "-m", "oprb.download", "models", "--models", model_id], project)
        return run_benchmark(project, runtime, database, backup, minutes, model_id, mirror, selection)


if __name__ == "__main__" and sys.argv[1:2] == ["--benchmark"]:
    import torch

    # Running this file by absolute path adds /marimo, not the project, to sys.path.
    sys.path.insert(0, str(Path.cwd()))
    sys.argv.pop(1)
    module = "oprb.benchmark"
    if sys.argv[1:2] == ["--subset1000"]:
        sys.argv.pop(1)
        module = "oprb.subset"
    torch.cuda.reset_peak_memory_stats()
    try:
        runpy.run_module(module, run_name="__main__")
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    finally:
        print(f"VRAM đỉnh (PyTorch): {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB đã cấp phát, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB allocator giữ.", flush=True)
