"""Воспроизводимый запуск варианта 7 и демонстрации ЛР12."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def save_sheet(path, images, labels):
    from PIL import Image, ImageDraw

    columns = 8
    tile = 64
    label_height = 22
    rows = math.ceil(len(images) / columns)
    sheet = Image.new("RGB", (columns * tile, rows * (tile + label_height)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (pixels, label) in enumerate(zip(images, labels, strict=True)):
        row, column = divmod(i, columns)
        x, y = column * tile, row * (tile + label_height)
        image = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.NEAREST)
        sheet.paste(image, (x, y))
        draw.text((x + 4, y + tile + 2), label, fill="#17202a")
    sheet.save(path)


def loss_plot(path, records):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    for axis, key, title in zip(
        axes.flat, ("lg", "ld", "d_real", "d_fake"),
        ("Потеря G", "Потеря D", "D на реальных", "D на сгенерированных"), strict=True,
    ):
        for mode, record in records.items():
            values = record["history"][key]
            axis.plot(range(1, record["config"]["steps"] + 1, 10), values, label=mode)
        axis.set_title(title)
        axis.set_xlabel("Шаг обучения")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=135)
    plt.close(fig)


def save_samples(path, tensor, label):
    images = tensor.mul(255).round().byte().permute(0, 2, 3, 1).numpy()
    save_sheet(path, images, [f"{label} {i + 1:02d}" for i in range(len(images))])


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fit(lab, kind, config, seed, folder, mode, settings, snapshots):
    path = folder / f"{mode}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    started_at = datetime.now(timezone.utc).isoformat()
    train = lab.G.L.dataset(kind)[0][:config["n_train"]]
    models = {}
    copy_seconds = 0.0

    def snapshot(step, generator):
        nonlocal copy_seconds
        started = time.perf_counter()
        models[step] = deepcopy(generator)
        copy_seconds += time.perf_counter() - started

    started = time.perf_counter()
    generator, history = lab.train_gan(train, config, seed, snapshots, snapshot)
    seconds = time.perf_counter() - started - copy_seconds
    metrics = lab.metrics(generator, kind, seed)
    checkpoints = {}
    for step, model in models.items():
        end = (step + 9) // 10
        start = max(0, end - 10)
        checkpoints[str(step)] = {
            **lab.metrics(model, kind, seed),
            **{key: sum(values[start:end]) / (end - start)
               for key, values in history.items()},
        }
        samples = lab.sample(model, settings["samples_per_mode"], settings["sample_seed"])
        save_samples(folder / f"{mode}_{seed}_step_{step:04}.png", samples, mode)

    record = dict(mode=mode, seed=seed, config=config, started_at=started_at,
                  history=history, checkpoints=checkpoints, metrics=dict(**metrics, seconds=seconds))
    write_json(path, record)
    print(f"{folder.name} {mode} seed {seed}: {seconds:.1f} с", flush=True)
    return record


def run_group(lab, out, settings, variant, seeds):
    kind, a, b = lab.variant_settings(variant)
    if ({key for key in a if a[key] != b[key]} != {"smooth"}
            or (a["smooth"], b["smooth"]) != (1.0, 0.9)
            or a["steps"] != settings["snapshots"][-1]
            or kind != "disc"):
        raise ValueError("Конфигурации A и B не соответствуют протоколу ЛР12.")

    out.mkdir(parents=True, exist_ok=True)
    diagnostic_seed = settings["diagnostic_seed"]
    records = []
    for seed in seeds:
        snapshots = settings["snapshots"] if seed == diagnostic_seed else ()
        for mode, config in (("A", a), ("B", b)):
            records.append(fit(lab, kind, config, seed, out, mode, settings, snapshots))

    diagnostics = {r["mode"]: r for r in records if r["seed"] == diagnostic_seed}
    loss_plot(out / "training_curves.png", diagnostics)
    save_samples(out / "real_test.png",
                 lab.G.L.dataset(kind)[1][:settings["samples_per_mode"]], "Real")
    write_csv(out / "checkpoint_metrics.csv",
              ["mode", "seed", "step", "nn_psnr", "coverage", "diversity", "lg", "ld", "d_real", "d_fake"],
              [dict(mode=r["mode"], seed=r["seed"], step=step, **data)
               for r in diagnostics.values() for step, data in r["checkpoints"].items()])
    write_csv(out / "per_seed_metrics.csv", ["seed", "mode", *lab.METRICS],
              [dict(seed=r["seed"], mode=r["mode"], **r["metrics"]) for r in records])
    return records


def summarize(lab, records, settings, out):
    values = {
        mode: {key: [r["metrics"][key] for r in records if r["mode"] == mode] for key in lab.METRICS}
        for mode in ("A", "B")
    }
    rows = []
    reference = {}
    for key, mean_a, s_a, mean_b, delta, ratio, exceeds_2s in lab.summarize(values["A"], values["B"]):
        tolerance = settings["tolerances"].get(key)
        rows.append(dict(metric=key, A=mean_a, s_A=s_a, B=mean_b, delta=delta,
                         abs_delta_over_s=ratio if math.isfinite(ratio) else None,
                         exceeds_2s=exceeds_2s, tolerance=tolerance,
                         exceeds_tolerance=abs(delta) > tolerance if tolerance is not None else None))
        if key in settings["engee_reference"]:
            ref = settings["engee_reference"][key]
            reference[key] = {
                mode: dict(delta=mean - ref[mode], within_2s=abs(mean - ref[mode]) <= 2 * ref["s_A"])
                for mode, mean in (("A", mean_a), ("B", mean_b))
            }

    primary = next(row for row in rows if row["metric"] == settings["primary_metric"])
    verdict = "эффект не найден при пяти seed"
    if primary["exceeds_2s"] and primary["exceeds_tolerance"]:
        verdict = "помог" if primary["delta"] > 0 else "навредил"
    write_json(out / "metrics.json", dict(rows=rows, primary_metric=primary["metric"], verdict=verdict))
    write_json(out / "engee_comparison.json", reference)
    return rows


def run(out, settings, *, phase="all"):
    source = Path(__file__).resolve().parent
    os.environ["LAB_THREADS"] = str(settings["threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")

    import lab12_lib as lab
    import matplotlib
    import numpy as np
    import PIL
    import torch

    torch.set_num_threads(settings["threads"])
    if lab.DEVICE != "cpu" or list(lab.SEEDS) != settings["seeds"]:
        raise ValueError("Выберите среду CPU и серию seed 101–105.")

    out.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        settings=settings, dataset_seed=7, n_eval=lab.G.N_EVAL, coverage_k=lab.G.K_COVER,
        groups={name: dict(dataset=kind, A=a, B=b) for name, (kind, a, b) in (
            ("demo", lab.variant_settings(settings["demo_variant"])),
            ("variant", lab.variant_settings(settings["variant"])),
        )},
        environment=dict(platform=platform.platform(), python=platform.python_version(),
                         torch=str(torch.__version__), cuda_build=torch.version.cuda,
                         device=lab.DEVICE, torch_threads=torch.get_num_threads(),
                         torch_interop_threads=torch.get_num_interop_threads(),
                         available_cpus=(len(os.sched_getaffinity(0))
                                         if hasattr(os, "sched_getaffinity") else os.cpu_count()),
                         numpy=np.__version__, pillow=PIL.__version__, matplotlib=matplotlib.__version__,
                         source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted(source.glob("lab*.py"))}),
    )
    path = out / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Среда или настройки изменились. Укажите новый каталог запуска.")
    else:
        write_json(path, protocol)

    if phase in ("all", "demo"):
        run_group(lab, out / "demo01", settings, settings["demo_variant"], [settings["diagnostic_seed"]])
    if phase in ("all", "variant"):
        records = run_group(lab, out / "variant07", settings, settings["variant"], settings["seeds"])
        rows = summarize(lab, records, settings, out / "variant07")
        write_json(out / "passport.json", dict(**protocol, finished_at=datetime.now(timezone.utc).isoformat(),
                                              status="AWAITING_VISUAL_REVIEW"))
        return rows
    return None


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/run_config.json")
    parser.add_argument("--out", type=Path, default=root / "artifacts/run")
    parser.add_argument("--phase", choices=("all", "demo", "variant"), default="all")
    args = parser.parse_args()
    run(args.out, json.loads(args.config.read_text(encoding="utf-8")), phase=args.phase)
