"""Resolve a training config for launch and record run_config.json.

python -m training.prepare_run --config training/configs/sft.yaml [--data-root DIR] [--ckpt-root DIR] \
    --out-config /tmp/sft.resolved.yaml

`halo launch` runs from the Halo checkout, so relative `dataset` entries and `output_dir` are rewritten
to absolute paths: datasets under --data-root (default: project root), output_dir under --ckpt-root.
Writes <output_dir>.run_config.json (config, seed, git commit, Halo image, GPU) beside the output dir, since
Halo refuses to start in a non-empty output_dir, and prints `--resume_from_checkpoint=true` if a complete
checkpoint already exists (the caller appends it). After training, `--finalize` copies it into output_dir.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _abs(p: str, base: Path, strip: str | None = None) -> str:
    if "://" in p or os.path.isabs(p):
        return p
    if strip and p.startswith(strip + "/"):
        p = p[len(strip) + 1:]
    return str(base / p)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.environ.get("PLANSMALL_GIT_COMMIT")


def _gpu() -> str | None:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       text=True).strip().splitlines()[0]
    except Exception:
        return None


def has_complete_checkpoint(out: Path) -> bool:
    return any((d / "trainer_state.json").exists() for d in out.glob("checkpoint-*"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", default=str(ROOT), help="base for relative dataset paths ('data/' prefix kept)")
    ap.add_argument("--ckpt-root", default=str(ROOT), help="base for a relative output_dir ('ckpts/' prefix kept)")
    ap.add_argument("--strip-prefix", action="store_true",
                    help="drop the leading 'data/' and 'ckpts/' (for volumes mounted at /data and /ckpts)")
    ap.add_argument("--out-config", default=None)
    ap.add_argument("--finalize", action="store_true", help="copy <output_dir>.run_config.json into output_dir")
    a = ap.parse_args(argv)
    if not a.finalize and not a.out_config:
        ap.error("--out-config is required")

    cfg = yaml.safe_load(open(a.config))
    ds = cfg["dataset"] if isinstance(cfg["dataset"], list) else [cfg["dataset"]]
    cfg["dataset"] = [_abs(d, Path(a.data_root), "data" if a.strip_prefix else None) for d in ds]
    out = Path(_abs(cfg["output_dir"], Path(a.ckpt_root), "ckpts" if a.strip_prefix else None))
    cfg["output_dir"] = str(out)
    side = out.parent / (out.name + ".run_config.json")
    if a.finalize:
        shutil.copy(side, out / "run_config.json")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_config).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_config, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    run_cfg = {"config_file": a.config, "config": cfg, "seed": cfg.get("seed"), "git_commit": _git_commit(),
               "halo_image": os.environ.get("HALO_IMAGE_NAME"), "gpu": _gpu()}
    with open(side, "w") as f:
        json.dump(run_cfg, f, indent=2)
    if has_complete_checkpoint(out):
        print("--resume_from_checkpoint=true")


if __name__ == "__main__":
    main()
