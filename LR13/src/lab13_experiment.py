"""Протокол варианта 7 поверх учебной реализации FID."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_samples(path, images):
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (8 * 64, 4 * 82), "white")
    draw = ImageDraw.Draw(sheet)
    for index, data in enumerate(images):
        row, col = divmod(index, 8)
        x, y = col * 64, row * 82
        sheet.paste(Image.fromarray(data).resize((64, 64), Image.Resampling.NEAREST), (x, y))
        draw.text((x + 4, y + 64), f"{index + 1:02d}", fill="#111827")
    sheet.save(path)


def series_plot(path, points):
    import matplotlib.pyplot as plt

    sizes = [p["n"] for p in points]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.errorbar(sizes, [p["mean"] for p in points], yerr=[p["s"] for p in points],
                fmt="o-", capsize=5, color="#264c78")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, labels=[str(n) for n in sizes])
    ax.set_xlabel("Число реальных и сгенерированных изображений с каждой стороны")
    ax.set_ylabel("FID")
    ax.set_title("Одна модель base_3000, пять подвыборок")
    ax.grid(alpha=0.24)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def diagnostics(lab, np, kind, rows, settings, out):
    features = lab.load_feats(kind)
    real = features["real_train_bilinear"]
    generated = features["base_3000_bilinear"]
    seeds = settings["seeds"]

    def samples(r, g, n, seed):
        rng = np.random.default_rng(seed)
        return (r[rng.choice(len(r), n, replace=False)].astype(np.float64),
                g[rng.choice(len(g), n, replace=False)].astype(np.float64))

    fid_by_n = {n: [] for n in settings["sizes"]}
    for row in rows:
        fid_by_n[row["n"]].append(row["fid"])
    for n, values in fid_by_n.items():
        if not values:
            print(f"График FID: N={n}", flush=True)
            values.extend(lab.frechet(*samples(real, generated, n, seed)) for seed in seeds)
    curve = [dict(n=n, mean=float(np.mean(values)), s=float(np.std(values, ddof=1)), values=values)
             for n, values in fid_by_n.items()]
    write_json(out / "fid_curve.json", curve)
    write_csv(out / "fid_curve.csv", [dict(n=p["n"], fid_mean=p["mean"], s=p["s"],
                                         **{f"seed_{s}": x for s, x in zip(seeds, p["values"], strict=True)})
                                      for p in curve])
    series_plot(out / "fid_curve.png", curve)

    print("Проверка FID на независимых выборках N(0, I)", flush=True)
    rng = np.random.default_rng(1301)
    checks = {str(n): lab.frechet(rng.standard_normal((n, 2048)), rng.standard_normal((n, 2048)))
              for n in (500, 2000)}
    assert checks["500"] > checks["2000"] > 0
    write_json(out / "gaussian_check.json", dict(seed=1301, features=2048, fid=checks))

    print("Контроль ошибок сравнения FID", flush=True)
    n = 1000
    matched_fid = next(p["mean"] for p in curve if p["n"] == n)
    strong = features["strong_3000_bilinear"]
    strong_fid = float(np.mean([lab.frechet(*samples(real, strong, n, s)) for s in seeds]))
    nearest_fake = features["base_3000_nearest"]
    nearest_real = features["real_train_nearest"]
    mixed_fid = float(np.mean([lab.frechet(*samples(real, nearest_fake, n, s)) for s in seeds]))
    nearest_fid = float(np.mean([lab.frechet(*samples(nearest_real, nearest_fake, n, s)) for s in seeds]))
    base_500 = next(p["mean"] for p in curve if p["n"] == 500)
    write_json(out / "intentional_errors.json", {
        "one_subset": {str(s): fid for s, fid in zip(seeds, fid_by_n[500], strict=True)},
        "unequal_n": {"base_500": base_500, "base_1000": matched_fid, "strong_1000": strong_fid,
                      "mixed_n_delta": strong_fid - base_500, "same_n_delta": strong_fid - matched_fid},
        "resize": {"bilinear": matched_fid, "nearest": nearest_fid, "mixed": mixed_fid, "n": n},
    })

    with np.load(lab.gen_path(kind)) as pools:
        save_samples(out / "generated_samples.png", pools["base_3000"][:32].transpose(0, 2, 3, 1))
    train = lab.L.dataset(kind)[0][:32]
    save_samples(out / "real_samples.png", train.mul(255).round().byte().permute(0, 2, 3, 1).numpy())


def calculate(lab, np, settings, work, out, *, with_diagnostics=True):
    kind, a, b = lab.variant_settings(settings["variant"])
    if kind != settings["dataset"] or list(lab.SEEDS) != settings["seeds"]:
        raise ValueError("Конфигурация не соответствует варианту и seed ЛР13.")
    if (a["n"], b["n"]) != (500, 2000) or {k for k in a if a[k] != b[k]} != {"n", "n_real"}:
        raise ValueError("Единственный фактор варианта 7 — N с обеих сторон.")

    import torch

    out.mkdir(parents=True, exist_ok=True)
    weight = Path(torch.hub.get_dir()) / "checkpoints/pt_inception-2015-12-05-6726825d.pth"
    passport = dict(
        config=settings, dataset=kind, dataset_seed=7, training_seed=101, training_steps=3000,
        modes={"A": a, "B": b}, feature_dim=2048, layer="pool3", resize_px=[299, 299],
        batch_inception=50, pool_n=lab.POOL, kid_n_max=1000, kid_scale=1000,
        fid_inf_sizes={"A": [125, 250, 500], "B": [500, 1000, 2000]},
        dependencies={pkg: importlib.metadata.version(pkg)
                      for pkg in ("torch", "torchvision", "pytorch-fid", "numpy", "pillow", "matplotlib")},
        python=platform.python_version(), platform=platform.platform(), device=lab.DEVICE,
        torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
        blas_threads={key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        sha256={
            "images": digest(work / lab.gen_path(kind)), "features": digest(work / lab.feat_path(kind)),
            "inception_weights": digest(weight) if weight.is_file() else None,
            "source": {name: digest(Path(__file__).with_name(name))
                       for name in ("lab07_lib.py", "lab11_lib.py", "lab13_lib.py", "lab13_experiment.py")},
        },
    )
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != passport:
        raise ValueError("Параметры или окружение изменились. Укажите новый каталог результатов.")
    write_json(protocol_path, passport)
    rows = []
    saved = out / "subset_records.json"
    existing = {(row["mode"], row["seed"]): row
                for row in json.loads(saved.read_text(encoding="utf-8"))} if saved.exists() else {}
    for seed in settings["seeds"]:
        for mode, cfg in (("A", a), ("B", b)):
            row = existing.get((mode, seed))
            if row is None:
                print(f"FID {mode}: N={cfg['n']}, seed={seed}", flush=True)
                started_at = datetime.now(timezone.utc).isoformat()
                row = dict(mode=mode, seed=seed, n=cfg["n"], n_real=cfg["n_real"],
                           started_at=started_at, **lab.measure(kind, cfg, seed))
            rows.append(row)
            write_json(saved, rows + [r for k, r in existing.items()
                                      if k not in {(q["mode"], q["seed"]) for q in rows}])
    write_csv(out / "per_seed_metrics.csv", rows)

    values = [{k: [r[k] for r in rows if r["mode"] == mode] for k in lab.METRICS} for mode in ("A", "B")]
    summary, comparison = [], {}
    for key, mean_a, s_a, mean_b, change, ratio, exceeds in lab.G.summarize(*values):
        tolerance = settings["tolerance_fraction"] * abs(mean_a)
        summary.append(dict(metric=key, A=mean_a, s_A=s_a, B=mean_b, delta=change,
                            abs_delta_over_s=ratio if math.isfinite(ratio) else None,
                            exceeds_2s=exceeds, tolerance=tolerance,
                            exceeds_tolerance=abs(change) >= tolerance))
        if key in settings["engee_reference"]:
            ref = settings["engee_reference"][key]
            comparison[key] = {mode: dict(delta=mean - ref[mode], within_2s=abs(mean - ref[mode]) <= 2 * ref["s_A"])
                               for mode, mean in (("A", mean_a), ("B", mean_b))}
    write_json(out / "metrics.json", summary)
    write_json(out / "engee_comparison.json", comparison)
    if with_diagnostics:
        diagnostics(lab, np, kind, rows, settings, out)
    write_json(out / "passport.json", {**passport, "finished_at": datetime.now(timezone.utc).isoformat(),
                                      "measurements": len(rows), "diagnostics": with_diagnostics})


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/run_config.json")
    parser.add_argument("--work", type=Path, default=root / "scratch/pools")
    parser.add_argument("--out", type=Path, default=root / "scratch/run")
    parser.add_argument("--phase", choices=("prepare", "calculate", "all"), default="all")
    parser.add_argument("--repeat", action="store_true", help="Только повторить измерения основных подвыборок.")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("LAB_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(settings["threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")

    import numpy as np
    import lab13_lib as lab

    if lab.DEVICE != "cpu":
        raise RuntimeError("Учебный протокол рассчитан на CPU.")
    work, out = args.work.resolve(), args.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    if args.phase in ("all", "prepare"):
        lab.inception()
        lab.train_pools(settings["dataset"])
        lab.extract(settings["dataset"])
    if args.phase in ("all", "calculate"):
        calculate(lab, np, settings, work, out, with_diagnostics=not args.repeat)


if __name__ == "__main__":
    main()
