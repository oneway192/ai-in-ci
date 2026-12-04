"""Run the variant pair or an independent check using the teaching library."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("phase", choices=["pair", "repeat", "threads"])
parser.add_argument("--inputs", type=Path, default=Path("inputs"))
parser.add_argument("--output", type=Path, default=Path("out14"))
args = parser.parse_args()
protocol_path = Path(__file__).resolve().parent.parent / "configs/protocol.json"
protocol = json.loads(protocol_path.read_text())
threads = protocol["thread_check"] if args.phase == "threads" else protocol["threads"]
for name in ("LAB_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = str(threads)
os.environ["STYLE_SCALE"] = str(protocol["style_scale"])

import lab14_lib as lab
import numpy as np
import PIL
import torch
import torchvision
from PIL import Image, ImageDraw

torch.set_num_interop_threads(protocol["interop_threads"])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def main():
    content_name, style_name, a, b = lab.variant_settings(protocol["variant"])
    fixed = dict(protocol["fixed"], style_layers=tuple(protocol["fixed"]["style_layers"]))
    assert (content_name, style_name, a, b) == (
        protocol["content"], protocol["style"],
        dict(fixed, ratio=protocol["ratio"]["A"]),
        dict(fixed, ratio=protocol["ratio"]["B"]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / f"{args.phase}.json"
    if lock.exists():
        raise SystemExit(f"Use a fresh output directory or retain completed {lock}")
    content_path, style_path = (args.inputs / name for name in (content_name, style_name))
    source_hashes = {path.name: digest(path) for path in (content_path, style_path)}
    started = utc()
    print(started, args.phase, threads, source_hashes, flush=True)
    size = a["size"]
    content, style = (lab.load(path, size) for path in (content_path, style_path))
    start = time.perf_counter()
    with torch.no_grad():
        lab.features(content, lab.STYLE_ALL + ("relu4_2",))
    warmup = time.perf_counter() - start
    weights_url = lab.VGG19_Weights.IMAGENET1K_V1.url
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights_url.split("/")[-1]
    jobs = {"pair": [("A", a), ("B", b)],
            "repeat": [("A_repeat", a)], "threads": [("A_one_thread", a)]}
    results = {}
    for label, cfg in jobs[args.phase]:
        start = time.perf_counter()
        output, history = lab.stylize(content, style, cfg)
        seconds = time.perf_counter() - start
        metrics = lab.metrics(output, content, style)
        image = args.output / f"{label}.png"
        pixels = lab.save(output, image)
        with (args.output / f"{label}_loss.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["closure", "content", "style_scaled", "total"])
            for evaluation, (lc, ls) in enumerate(history, 1):
                writer.writerow([evaluation, lc, ls, cfg["ratio"] * lc + ls])
        result = dict(config=cfg, metrics=metrics, seconds=round(seconds, 3),
                      evals=len(history), loss_first=history[0], loss_last=history[-1],
                      pixel_sha256=pixels, png_sha256=digest(image))
        results[label] = result
        print(utc(), label, json.dumps(result), flush=True)
    if args.phase == "pair":
        sheet = Image.new("RGB", (4 * size, size + 24), "white")
        draw = ImageDraw.Draw(sheet)
        tiles = [Image.fromarray((content[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)),
                 Image.open(args.output / "A.png"), Image.open(args.output / "B.png"),
                 Image.fromarray((style[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))]
        for idx, (label, tile) in enumerate(zip(["Content", "A | alpha/beta = 0.01",
                                                       "B | alpha/beta = 0.001", "Style"], tiles)):
            draw.text((idx * size + 5, 5), label, fill="black")
            sheet.paste(tile, (idx * size, 24))
        sheet.save(args.output / "comparison.png")
    passport = dict(phase=args.phase, start_utc=started, end_utc=utc(),
                    cwd=str(Path.cwd()), host_platform=platform.platform(), python=sys.version,
                    python_executable=sys.executable, torch=torch.__version__,
                    torchvision=torchvision.__version__, numpy=np.__version__, pillow=PIL.__version__,
                    cuda_available=torch.cuda.is_available(), cpu_affinity_count=len(os.sched_getaffinity(0))
                    if hasattr(os, "sched_getaffinity") else os.cpu_count(), intra_threads=torch.get_num_threads(),
                    interop_threads=torch.get_num_interop_threads(), torch_build=torch.__config__.show(),
                    vgg_weights=weights_url, vgg_weights_sha256=digest(checkpoint),
                    image_sha256=source_hashes, protocol_sha256=digest(protocol_path),
                    lab_library_sha256=digest(Path(lab.__file__)), runner_sha256=digest(Path(__file__)),
                    warmup_seconds=round(warmup, 3), results=results)
    temp = lock.with_suffix(".tmp")
    temp.write_text(json.dumps(passport, indent=2) + "\n")
    temp.replace(lock)


if __name__ == "__main__":
    main()
