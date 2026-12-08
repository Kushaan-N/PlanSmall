"""Training on Modal (H100, Halo hopper image). Calls the plain CLIs; no project logic here.

modal run modal_app/train.py::sft --config training/configs/sft_smoke.yaml
modal run --detach modal_app/train.py::sft --config training/configs/sft.yaml
modal volume get plansmall-ckpts sft/ ./ckpts/sft/

Datasets come from the plansmall-data volume (/data), checkpoints go to plansmall-ckpts (/ckpts/<run>).
A restart resumes from the latest complete checkpoint in the run's output_dir.
"""
import shlex
import subprocess
import sys
import threading

from modal_app.common import GPU, HALO_IMAGE, VOLUMES, _sh, app, ckpt_vol, hf_cache, secrets

_COMMIT_EVERY_S = 600


def _periodic_commit(stop: threading.Event):
    while not stop.wait(_COMMIT_EVERY_S):
        try:
            ckpt_vol.commit()
        except Exception as e:  # a failed background commit must not kill training
            print(f"[train] periodic commit failed: {e}", flush=True)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=60 * 60 * 3, secrets=secrets,
              env={"HALO_IMAGE_NAME": HALO_IMAGE})
def sft(config: str = "training/configs/sft.yaml"):
    resolved = "/tmp/sft.resolved.yaml"
    prep = subprocess.run(
        [sys.executable, "-m", "training.prepare_run", "--config", config, "--data-root", "/data",
         "--ckpt-root", "/ckpts", "--strip-prefix", "--out-config", resolved],
        check=True, cwd="/repo", capture_output=True, text=True)
    extra = prep.stdout.split()
    _sh(f"cat {resolved}")
    stop = threading.Event()
    threading.Thread(target=_periodic_commit, args=(stop,), daemon=True).start()
    try:
        _sh(shlex.join(["halo", "launch", "sft", resolved, *extra]))
        _sh(shlex.join([sys.executable, "-m", "training.prepare_run", "--config", config, "--data-root", "/data",
                        "--ckpt-root", "/ckpts", "--strip-prefix", "--finalize"]))
    finally:
        stop.set()
        ckpt_vol.commit()
        hf_cache.commit()
