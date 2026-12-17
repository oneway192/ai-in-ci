"""Peer repeat of variant 7 A1, against the original run's pixel hashes."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import experiment1516 as exp


def inputs(run_dir):
    reference = json.loads((run_dir / "passport.json").read_text(encoding="utf-8"))
    prior = json.loads((run_dir / "repeat.json").read_text(encoding="utf-8"))
    baseline = {key: prior[key] for key in ("label", "sha_raw_saved", "sha_final_saved")}
    if reference.get("protocol_confirmed_before_generation") is not True:
        raise ValueError("Invalid original passport: protocol confirmation is missing")
    if baseline.get("label") != "A1" or any(
        not re.fullmatch(r"[0-9a-f]{64}", baseline.get(k, ""))
        for k in ("sha_raw_saved", "sha_final_saved")
    ):
        raise ValueError("Invalid A1 baseline")
    return reference, baseline


def run(args):
    if not args.check and args.out.exists():
        raise FileExistsError(f"Output already exists: {args.out}")
    reference, baseline = inputs(args.run)
    aa, bb, style, hashes = exp.preflight(argparse.Namespace(
        lab=ROOT, style=args.style
    ))
    expected = reference["config"]
    if expected["variant"] != 7 or expected["hashes"] != hashes:
        raise ValueError("Inputs differ from the variant 7 passport")
    if args.check:
        print("CHECK_OK: sources, prompts, style reference and A1 baseline verified")
        return

    L, S = exp.compute_libs()
    prompts = exp.student_and_assistant(aa, bb, L)
    current = json.loads(json.dumps(exp.uspec(L, S, prompts, hashes)))
    current_sw = current.pop("software")
    expected_sw = expected.pop("software")
    if current != expected:
        raise ValueError("Experiment settings differ from the variant 7 passport")
    a, b = expected_sw["packages"], current_sw["packages"]
    package_differences = {
        name: {"original": a.get(name), "peer": b.get(name)}
        for name in sorted(a.keys() | b.keys()) if a.get(name) != b.get(name)
    }
    print("Peer environment:", json.dumps(current_sw), flush=True)
    print("Package differences:", json.dumps(package_differences), flush=True)
    print("Generating A1 from the original prompt and seed...", flush=True)
    pipe = L.load_pipe(exp.THREADS)
    raw = L.generate(pipe, prompts["A"][0], exp.SEEDS[0], size=512)
    del pipe
    print("Stylizing A1 and applying the original sharpening...", flush=True)
    st = S.load(str(style), S.BASE["size"])
    _, final = exp.make_final(raw, st, L, S)
    report = {**baseline, "variant": 7, "seed": exp.SEEDS[0],
              "sha_raw_repeat": exp.pixel_sha(raw), "sha_final_repeat": exp.pixel_sha(final),
              "utc": exp.utc(), "original_software": expected_sw, "peer_software": current_sw,
              "same_software": current_sw == expected_sw, "package_differences": package_differences}
    for stage in ("raw", "final"):
        report[f"{stage}_equal"] = report[f"sha_{stage}_saved"] == report[f"sha_{stage}_repeat"]
    report["equal"] = report["raw_equal"] and report["final_equal"]
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"raw_equal={report['raw_equal']}; final_equal={report['final_equal']}")
    print(f"Result: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts" / "run", help="Original run with passport.json and repeat.json")
    parser.add_argument("--style", type=Path, help="Path to the original Kandinsky style image")
    parser.add_argument("--check", action="store_true", help="Verify inputs without loading models")
    parser.add_argument("--out", type=Path, default=Path("repeat_classmate.json"))
    try:
        run(parser.parse_args())
    except (ValueError, OSError, ImportError) as exc:
        sys.exit(f"Repeat stopped: {exc}")
