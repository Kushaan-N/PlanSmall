"""SFT data generation on Modal (CPU only). Calls the plain CLI; no project logic here.

modal run modal_app/datagen.py::make_sft                       # full build -> /data/sft/train.jsonl
modal run modal_app/datagen.py::make_sft --extra "--n-easy 10 --n-medium 10 --n-general 5"   # smoke
modal volume get plansmall-data sft/ ./data/sft/
"""
import shlex
import sys

from modal_app.common import VOLUMES, _sh, app, data_vol, hf_cache, secrets


@app.function(volumes=VOLUMES, secrets=secrets, cpu=4, memory=8192, timeout=60 * 60)
def make_sft(out: str = "/data/sft/train.jsonl", extra: str = ""):
    cmd = [sys.executable, "-m", "training.data_gen.make_sft", "--out", out] + shlex.split(extra)
    try:
        _sh(shlex.join(cmd))
        _sh(shlex.join([sys.executable, "-m", "plansmall.eval.contamination", "--train", out,
                        "--eval", "/data/eval/test.jsonl", "--out", out.rsplit("/", 1)[0] + "/contamination.md"]),
            check=False)
    finally:
        data_vol.commit()  # keep the API cache even if the build fails
        hf_cache.commit()
