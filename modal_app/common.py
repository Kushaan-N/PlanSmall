"""Shared Modal definitions. Modal is only the launcher; no project logic lives here.

Run from the repo root:  modal run modal_app/common.py::hello   (and ::hello_eval)
Images and Modal settings follow docs/halo/human-docs/modal.md (Halo v1.3.0).
"""
import os
import subprocess
import sys

# Keep Modal's runtime apart from Halo's Python packages (docs/halo/human-docs/modal.md).
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal  # noqa: E402

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # training (H100)
HALO_EVAL_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # eval / RL rollouts (H100)
GPU = "H100"  # everything we report runs on H100

_IGNORE = ["data/", "results/", ".git/", "trajectories/", "logs/", "docs/halo/", "**/__pycache__/",
           ".pytest_cache/", "*.egg-info/"]
# PYTHONPATH is not overridden: the vLLM image sets its own (/opt/vllm_patches...). Commands run
# with cwd=/repo, so `python -m plansmall...` finds the project.
_ENV = {"HF_HOME": "/cache/hf", "MUJOCO_GL": "egl", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


# Modal's in-container runtime deps (modal/builder/2025.06.txt) that the vLLM image lacks (grpclib, h2,
# cbor2, ...). Installed to a side dir appended to sys.path via a .pth file, so every package the image
# already ships (aiohttp, protobuf, ...) keeps the image's version.
_MODAL_RUNTIME_DEPS = ("grpclib==0.4.8 h2==4.2.0 hpack==4.1.0 hyperframe==6.1.0 cbor2==5.7.0 "
                       "aiohappyeyeballs==2.6.1 aiohttp==3.12.7 aiosignal==1.3.2 attrs==25.3.0 frozenlist==1.6.0 "
                       "multidict==6.4.4 propcache==0.3.1 yarl==1.20.0 protobuf==6.31.1 typing_extensions==4.13.2")
_ADD_MODAL_DEPS = [
    f"RUN python3 -m pip install --no-cache-dir --no-deps --target /opt/modal_deps {_MODAL_RUNTIME_DEPS}",
    "RUN echo /opt/modal_deps > \"$(python3 -c 'import site; print(site.getsitepackages()[0])')/zz_modal_deps.pth\"",
]


def _project_image(base: str, add_modal_deps: bool = False) -> modal.Image:
    return (
        # The vLLM image ships python3 only; Modal's builder calls `python`.
        modal.Image.from_registry(
            base,
            setup_dockerfile_commands=[
                'RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python',
                *(_ADD_MODAL_DEPS if add_modal_deps else []),
            ],
        )
        .entrypoint([])
        .pip_install_from_pyproject("pyproject.toml")
        .env(_ENV)
        .add_local_python_source("modal_app")
        .add_local_dir(".", remote_path="/repo", ignore=_IGNORE)
    )


image = _project_image(HALO_IMAGE)
eval_image = _project_image(HALO_EVAL_IMAGE, add_modal_deps=True)

app = modal.App("plansmall", image=image)

hf_cache = modal.Volume.from_name("plansmall-hf-cache", create_if_missing=True, version=2)  # model weights
data_vol = modal.Volume.from_name("plansmall-data", create_if_missing=True, version=2)  # SFT data, eval sets
ckpt_vol = modal.Volume.from_name("plansmall-ckpts", create_if_missing=True, version=2)  # adapters, GRPO logs
results_vol = modal.Volume.from_name("plansmall-results", create_if_missing=True, version=2)  # eval outputs

VOLUMES = {"/cache": hf_cache, "/data": data_vol, "/ckpts": ckpt_vol, "/results": results_vol}

secrets = [
    modal.Secret.from_name("huggingface"),  # HF_TOKEN
    modal.Secret.from_name("llm-apis"),     # OPENROUTER_API_KEY (A3 paraphrasing)
    modal.Secret.from_name("nebius"),       # NEBIUS_API_KEY
]


def _sh(cmd: str, check: bool = True):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check, cwd="/repo")


@app.function(gpu=GPU, volumes=VOLUMES, timeout=60 * 10)
def hello():
    """M0: GPU, driver (Halo needs R580+), torch, halo CLI, project tests, volume writes."""
    _sh("nvidia-smi")
    _sh("nvidia-smi --query-gpu=name,driver_version --format=csv")
    _sh(f"{sys.executable} -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())\"")
    _sh("halo launch --list")
    _sh("ls /repo")
    _sh(f"{sys.executable} -m pytest -q -x tests/test_contract.py tests/test_simulator.py", check=False)
    for mount, vol in VOLUMES.items():
        with open(f"{mount}/_m0_test.txt", "w") as f:
            f.write("ok\n")
        vol.commit()
    print("wrote _m0_test.txt to all four volumes", flush=True)


@app.function(image=eval_image, gpu=GPU, timeout=60 * 10)
def hello_eval():
    """Check the eval image: driver, torch, vllm import, project import."""
    _sh("nvidia-smi --query-gpu=name,driver_version --format=csv")
    _sh(f"{sys.executable} -c \"import torch, vllm, transformers; print('torch', torch.__version__, "
        f"torch.cuda.is_available(), 'vllm', vllm.__version__, 'transformers', transformers.__version__)\"")
    _sh(f"{sys.executable} -c \"import tabletop_sim, plansmall.eval.run; print('project import ok')\"")
