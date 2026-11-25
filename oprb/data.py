from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import tarfile

from .config import REGIONS


@dataclass(frozen=True)
class Page:
    region: str
    stem: str
    occlusion_type: str
    density_pct: float | None
    image: Path
    gt: Path

    @property
    def key(self):
        return f"{self.region}/{self.stem}"


def metadata(stem):
    parts = stem.split("__", 2)
    if len(parts) == 3 and re.fullmatch(r"\d+(?:p\d+)?pct", parts[1]):
        density = float(parts[1][:-3].replace("p", "."))
        if parts[0] and 0 <= density <= 100:
            return parts[0], density
    if parts[0] in {"Sim", "Through_Stamp"} and re.match(r"\d+\.tar_", parts[1] if len(parts) > 1 else ""):
        return parts[0], None
    raise ValueError(f"Unrecognized OPRB filename: {stem}")


def extract_flat(archive, destination, suffix, expected):
    destination.mkdir(parents=True, exist_ok=True)
    existing = {file.name for file in destination.glob(f"*{suffix}") if file.stat().st_size}
    if len(existing) == expected:
        return
    names = set()
    with tarfile.open(archive, mode="r|gz") as source:
        for member in source:
            name = PurePosixPath(member.name).name
            if not member.isfile() or not name.endswith(suffix):
                continue
            if name in names or Path(name).name != name or ":" in name or "\\" in name:
                raise ValueError(f"Duplicate or unsafe archive name: {name}")
            names.add(name)
            if name in existing:
                continue
            target = destination / name
            temp = target.with_suffix(".part")
            with source.extractfile(member) as incoming, temp.open("wb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            temp.replace(target)
    if len(names) != expected or existing - names:
        raise ValueError(f"Expected {expected} entries in {archive}, found {len(names)}")


def prepare_dataset(root):
    for region, count in REGIONS.items():
        for kind, suffix in (("img", ".jpg"), ("gt", ".txt")):
            extract_flat(root / "archives" / "test" / region / f"{kind}.tar.gz",
                         root / "test" / region / kind, suffix, count)
    pages = collect_pages(root)
    print(f"Verified {len(pages)} image/ground-truth pairs", flush=True)


def collect_pages(root):
    pages = []
    for region, count in REGIONS.items():
        folder = root / "test" / region
        images = {path.stem: path for path in (folder / "img").glob("*.jpg")}
        refs = {path.stem: path for path in (folder / "gt").glob("*.txt")}
        if len(images) != count or images.keys() != refs.keys():
            raise ValueError(f"{region}: {len(images)} images, {len(refs)} annotations, "
                             f"{len(images.keys() & refs.keys())} matches, expected {count}")
        for stem in sorted(images):
            kind, density = metadata(stem)
            pages.append(Page(region, stem, kind, density, images[stem], refs[stem]))
    return pages


def select_pages(pages, mode, seed):
    if mode == "full":
        return pages
    groups = defaultdict(list)
    for page in pages:
        key = (page.region,) if mode == "smoke" else (page.region, page.occlusion_type, page.density_pct)
        groups[key].append(page)
    rng = random.Random(seed)
    selected = []
    for key in sorted(groups, key=lambda group: (*group[:-1], str(group[-1]))):
        selected.extend(rng.sample(groups[key], min(1 if mode == "smoke" else 3, len(groups[key]))))
    return sorted(selected, key=lambda page: page.key)


def read_reference(path):
    with path.open(encoding="utf-8-sig") as source:
        fields = (line.rstrip("\r\n").split("\t") for line in source)
        # The released test archives use 10 TSV fields. The dataset card documents 11.
        return " ".join(row[0].strip() for row in fields if len(row) in (10, 11) and row[0].strip())
