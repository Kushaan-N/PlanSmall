"""Instruction paraphrasing with a teacher model and a separate judge model (OpenAI-compatible APIs).

A rewrite is kept only if the judge, shown the scene and the rewrite (not the original), recovers exactly
the scene's goal tuples. Every API call is cached in a JSONL file keyed by (scene seed, difficulty, role,
model), so a rerun with the same cache reproduces the same rows.

Keys come from the environment only: OPENROUTER_API_KEY (default provider) or NEBIUS_API_KEY.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tabletop_sim.api import Scene

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "nebius": ("https://api.studio.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
}
TEACHER_MODEL = "meta-llama/llama-3.3-70b-instruct"
JUDGE_MODEL = "qwen/qwen-2.5-72b-instruct"

PROMPT_VERSION = "v3"  # part of every cache key; bump when a prompt changes
TEACHER_SYSTEM = (
    "You rewrite instructions for a tabletop robot so they sound like a different person wrote them. "
    "The rewrite must ask for exactly the same end state as the original: the same objects, relations, regions "
    "and drawer states, nothing added and nothing dropped. Strict rules:\n"
    "1. Mention only the objects the original mentions. Never mention other objects, never say what should "
    "stay where it is, and never describe where things currently are.\n"
    "2. Write object names in plain words exactly as the original does (for example 'red cube' or "
    "'blue cylinder 2'), never with underscores.\n"
    "3. Mention a region only when the original asks to move something there.\n"
    "Vary sentence structure, word choice, the order of the requirements and tone (casual, terse, polite). "
    "Keep it to one or two sentences. Do not explain how to do it. Output only the rewritten instruction, "
    "with no quotes or preamble."
)
JUDGE_SYSTEM = (
    "You convert a tabletop robot instruction into the goal conditions it requires. "
    "Use only these forms, with object names exactly as listed in the scene:\n"
    '["on", A, B]: object A rests directly on object B\n'
    '["in", A, C]: object A is inside bowl or drawer C\n'
    '["at", A, R]: object A is in region R (left, center, right or shelf)\n'
    '["open", D]: drawer D is open\n'
    '["closed", D]: drawer D is closed\n'
    'Respond with only a JSON object {"goal": [...]} and nothing else.'
)


def _scene_lines(scene: Scene) -> str:
    return scene.to_prompt().split("Scene:\n", 1)[1].split("\n\nInstruction:", 1)[0]


STYLE_HINTS = [
    "casual and friendly", "terse, like a quick note", "polite and formal", "a question asking for help",
    "describing the desired end result rather than the actions", "using different verbs than the original",
    "starting with the last requirement", "like a busy coworker giving directions",
]


def teacher_messages(scene: Scene) -> list[dict]:
    hint = STYLE_HINTS[scene.seed % len(STYLE_HINTS)]  # deterministic per scene
    return [{"role": "system", "content": TEACHER_SYSTEM},
            {"role": "user", "content": f"Scene objects:\n{_scene_lines(scene)}\n\nOriginal instruction: "
                                        f"{scene.instruction}\n\nStyle for this rewrite: {hint}.\n\n"
                                        "Rewritten instruction:"}]


def judge_messages(scene: Scene, instruction: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"Scene:\n{_scene_lines(scene)}\n\nInstruction: {instruction}"}]


def clean_rewrite(text: str) -> str | None:
    t = text.strip().strip('"').strip("'").strip()
    t = re.sub(r"^(rewritten instruction|instruction)\s*:\s*", "", t, flags=re.I).strip().strip('"')
    if not t or "\n\n" in t or "_" in t or len(t) > 600:
        return None
    return " ".join(t.split())


def parse_goal(text: str) -> set[tuple] | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        g = json.loads(m.group(0))["goal"]
        return {tuple(x) for x in g}
    except Exception:
        return None


class Client:
    def __init__(self, provider: str = "openrouter", cache_path: str | None = None, max_retries: int = 6):
        url, env = PROVIDERS[provider]
        key = os.environ.get(env)
        if not key:
            raise SystemExit(f"{env} is not set (needed for provider {provider}).")
        self.provider, self.url, self.key, self.max_retries = provider, url, key, max_retries
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        self.lock = threading.Lock()
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    r = json.loads(line)
                    self.cache[r["key"]] = r

    def chat(self, key: str, model: str, messages: list[dict], temperature: float, seed: int,
             max_tokens: int = 300) -> str:
        if key in self.cache:
            return self.cache[key]["text"]
        body = json.dumps({"model": model, "messages": messages, "temperature": temperature, "seed": seed,
                           "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(self.url, data=body, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        err = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    out = json.load(r)
                text = out["choices"][0]["message"]["content"] or ""
                rec = {"key": key, "model": model, "provider": self.provider, "temperature": temperature,
                       "seed": seed, "messages": messages, "text": text}
                with self.lock:
                    self.cache[key] = rec
                    if self.cache_path:
                        with open(self.cache_path, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                return text
            except (urllib.error.URLError, KeyError, TimeoutError, json.JSONDecodeError) as e:
                err = e
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"API call failed after {self.max_retries} tries: {err}")


def paraphrase_one(client: Client, scene: Scene, teacher=TEACHER_MODEL, judge=JUDGE_MODEL) -> dict:
    """Returns a log dict; `accepted` and `instruction` say whether and what to use."""
    tag = f"{scene.difficulty}:{scene.seed}"
    tmsgs = teacher_messages(scene)
    log = {"prompt_version": PROMPT_VERSION, "teacher_model": teacher, "judge_model": judge, "teacher_messages": tmsgs,
           "original_instruction": scene.instruction, "accepted": False, "reason": None}
    try:
        raw = client.chat(f"teacher:{PROMPT_VERSION}:{teacher}:{tag}", teacher, tmsgs, temperature=0.9, seed=scene.seed)
    except RuntimeError as e:
        log["reason"] = f"teacher error: {e}"
        return log
    log["teacher_output"] = raw
    rewrite = clean_rewrite(raw)
    if rewrite is None:
        log["reason"] = "rewrite rejected by format filter"
        return log
    if rewrite.lower().strip(". ") == scene.instruction.lower().strip(". "):
        log["reason"] = "rewrite identical to original"
        return log
    jmsgs = judge_messages(scene, rewrite)
    log["judge_messages"] = jmsgs
    try:
        jraw = client.chat(f"judge:{PROMPT_VERSION}:{judge}:{tag}", judge, jmsgs, temperature=0.0, seed=0)
    except RuntimeError as e:
        log["reason"] = f"judge error: {e}"
        return log
    log["judge_output"] = jraw
    got = parse_goal(jraw)
    want = {tuple(g) for g in scene.goal}
    log["accepted"] = got == want
    log["reason"] = "judge goal matches" if got == want else f"judge goal mismatch: {sorted(got) if got else got}"
    if got == want:
        log["instruction"] = rewrite
    return log


def paraphrase_many(scenes: list[Scene], provider="openrouter", cache_path=None, workers=16,
                    teacher=TEACHER_MODEL, judge=JUDGE_MODEL) -> list[dict]:
    client = Client(provider, cache_path)
    done = [0]

    def run(s):
        r = paraphrase_one(client, s, teacher, judge)
        with client.lock:
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  paraphrased {done[0]}/{len(scenes)}", flush=True)
        return r

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run, scenes))
