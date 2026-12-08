"""PlanSmall eval.

python -m plansmall.eval.run --model <hf_id_or_path> [--adapter <path>] --split test --seeds 0 1 2 [--out results/<tag>]
python -m plansmall.eval.run --model <hf_id_or_path> [--adapter <path>] --fresh --n 2000 --seed-offset 2000000 [--out results/<tag>]
python -m plansmall.eval.run --write-test-set          # (re)write data/eval/test.jsonl

Sampling: temperature 0.7, top_p 0.95, max_new_tokens 512, one sample per scene per seed.
Uses vLLM if importable, otherwise batched HF generate.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from tabletop_sim.api import DIFFICULTIES, Scene, execute, generate
from tabletop_sim.planner import optimal_plan

from .metrics import aggregate, to_markdown

TEST_SEED_BASE = 1_000_000
TEST_PER_DIFFICULTY = 500
TEST_PATH = Path("data/eval/test.jsonl")


# ---- scene sets --------------------------------------------------------------------------
def test_scenes() -> list[Scene]:
    """Fixed eval set: seeds 1,000,000 + 500*i + j for difficulty i in (easy, medium, hard, heldout)."""
    out = []
    for i, d in enumerate(DIFFICULTIES):
        for j in range(TEST_PER_DIFFICULTY):
            out.append(generate(TEST_SEED_BASE + TEST_PER_DIFFICULTY * i + j, d))
    return out


def fresh_scenes(n: int, seed_offset: int) -> list[Scene]:
    """n fresh scenes, round-robin over the 4 difficulties, seeds seed_offset + k."""
    return [generate(seed_offset + k, DIFFICULTIES[k % 4]) for k in range(n)]


def load_test_set(path: Path = TEST_PATH) -> list[Scene]:
    if path.exists():
        with open(path) as f:
            return [Scene.from_dict(json.loads(line)) for line in f]
    return test_scenes()


def write_test_set(path: Path = TEST_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for s in test_scenes():
            f.write(json.dumps(s.to_dict()) + "\n")
    print(f"wrote {path}")


# ---- generation backends ------------------------------------------------------------------
def build_prompts(tokenizer, scenes):
    prompts = []
    for s in scenes:
        msgs = [{"role": "user", "content": s.to_prompt()}]
        try:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
        except TypeError:
            p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)
    return prompts


def _have_vllm() -> bool:
    try:
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


class VLLMBackend:
    def __init__(self, model, adapter, max_model_len=4096):
        from vllm import LLM
        self.adapter = adapter
        kw = {}
        if adapter:
            cfg = json.load(open(os.path.join(adapter, "adapter_config.json")))
            kw = {"enable_lora": True, "max_lora_rank": max(8, int(cfg.get("r", 16)))}
        self.llm = LLM(model=model, max_model_len=max_model_len, seed=0, dtype="bfloat16", **kw)
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, prompts, seed, temperature, top_p, max_new_tokens):
        from vllm import SamplingParams
        params = [SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_new_tokens,
                                 seed=seed * 1_000_003 + i) for i in range(len(prompts))]
        kw = {}
        if self.adapter:
            from vllm.lora.request import LoRARequest
            kw["lora_request"] = LoRARequest("adapter", 1, self.adapter)
        outs = self.llm.generate(prompts, params, **kw)
        return [(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outs]


class OracleBackend:
    """Emits the optimal plan. For pipeline smoke tests on CPU only (no model, no tokenizer)."""

    class _Tok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return msgs[0]["content"]

    def __init__(self, scenes):
        self.tokenizer = self._Tok()
        self.plans = {s.to_prompt(): json.dumps({"plan": optimal_plan(s)}, separators=(",", ":")) for s in scenes}

    def generate(self, prompts, seed, temperature, top_p, max_new_tokens):
        return [(self.plans[p], len(self.plans[p]) // 4) for p in prompts]


class HFBackend:
    def __init__(self, model, adapter, batch_size=32):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="auto")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.batch_size = batch_size

    def generate(self, prompts, seed, temperature, top_p, max_new_tokens):
        torch = self.torch
        torch.manual_seed(seed)
        out = []
        eos = self.tokenizer.eos_token_id
        for b in range(0, len(prompts), self.batch_size):
            batch = prompts[b:b + self.batch_size]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(
                self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                          max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
            gen = gen[:, enc["input_ids"].shape[1]:]
            for row in gen.tolist():
                n = len(row)
                for k, t in enumerate(row):
                    if t == eos or t == self.tokenizer.pad_token_id:
                        n = k + 1 if t == eos else k
                        break
                out.append((self.tokenizer.decode(row[:n], skip_special_tokens=True), n))
            print(f"  generated {min(b + self.batch_size, len(prompts))}/{len(prompts)}", flush=True)
        return out


# ---- main -------------------------------------------------------------------------------
def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--split", default="test", choices=["test"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed-offset", type=int, default=2_000_000)
    ap.add_argument("--difficulties", nargs="+", default=None, choices=DIFFICULTIES,
                    help="restrict to these difficulties (e.g. model selection on medium)")
    ap.add_argument("--n-per-difficulty", type=int, default=None, help="use only the first N scenes per difficulty")
    ap.add_argument("--out", default=None)
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf", "oracle"])
    ap.add_argument("--batch-size", type=int, default=32, help="HF backend only")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--write-test-set", action="store_true")
    a = ap.parse_args(argv)

    if a.write_test_set:
        write_test_set()
        return
    if not a.model:
        ap.error("--model is required")

    scenes = fresh_scenes(a.n, a.seed_offset) if a.fresh else load_test_set()
    if a.difficulties:
        scenes = [s for s in scenes if s.difficulty in a.difficulties]
    if a.n_per_difficulty:
        cnt: dict[str, int] = {}
        keep = []
        for s in scenes:
            cnt[s.difficulty] = cnt.get(s.difficulty, 0) + 1
            if cnt[s.difficulty] <= a.n_per_difficulty:
                keep.append(s)
        scenes = keep
    tag = a.out or os.path.join("results", (os.path.basename(a.adapter.rstrip("/")) if a.adapter
                                            else a.model.replace("/", "__")))
    out = Path(tag)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[eval] {len(scenes)} scenes x {len(a.seeds)} seeds -> {out}", flush=True)

    t0 = time.time()
    opt_len = [len(optimal_plan(s)) for s in scenes]
    print(f"[eval] optimal plans computed in {time.time() - t0:.1f}s", flush=True)

    backend_name = a.backend
    if backend_name == "auto":
        backend_name = "vllm" if _have_vllm() else "hf"
    t1 = time.time()
    if backend_name == "vllm":
        backend = VLLMBackend(a.model, a.adapter)
    elif backend_name == "oracle":
        backend = OracleBackend(scenes)
    else:
        backend = HFBackend(a.model, a.adapter, a.batch_size)
    print(f"[eval] backend={backend_name} loaded in {time.time() - t1:.1f}s", flush=True)
    prompts = build_prompts(backend.tokenizer, scenes)

    rows = []
    for seed in a.seeds:
        t2 = time.time()
        gens = backend.generate(prompts, seed, a.temperature, a.top_p, a.max_new_tokens)
        for s, p, (text, ntok), ol in zip(scenes, prompts, gens, opt_len):
            res = execute(s, text)
            rows.append({"seed": seed, "scene_seed": s.seed, "difficulty": s.difficulty, "prompt": p,
                         "output": text, "n_tokens": ntok, "opt_len": ol, "result": asdict(res)})
        print(f"[eval] seed {seed} done in {time.time() - t2:.1f}s", flush=True)

    agg = aggregate(rows)
    meta = {
        "model": a.model, "adapter": a.adapter or None, "backend": backend_name,
        "set": "fresh" if a.fresh else a.split, "n_scenes": len(scenes), "seeds": a.seeds,
        "seed_offset": a.seed_offset if a.fresh else None,
        "difficulties": a.difficulties, "n_per_difficulty": a.n_per_difficulty,
        "temperature": a.temperature, "top_p": a.top_p, "max_new_tokens": a.max_new_tokens,
        "git_commit": _git_commit(), "wall_time_s": round(time.time() - t0, 1),
        "python": sys.version.split()[0],
    }
    with open(out / "metrics.json", "w") as f:
        json.dump({"meta": meta, "metrics": agg}, f, indent=2)
    with open(out / "metrics.md", "w") as f:
        title = f"{a.model}" + (f" + {a.adapter}" if a.adapter else "") + f" ({meta['set']})"
        f.write(to_markdown(agg, title))
    with open(out / "samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(to_markdown(agg), flush=True)
    print(f"[eval] total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
