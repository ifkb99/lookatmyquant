"""Inkling and Qwen4 CUDA inference behind the shared OpenAI/Anthropic/Responses HTTP transport."""
from contextlib import ExitStack, closing
import os
import threading

from . import eos_ids, load_drafter, open_model, stream_tokens
from runtime_mlx.server import (
    ClientGone, EFFORTS, OutputParser, Qwen4OutputParser, RequestError, SPECIAL,
    _qwen4_effort, apply_repetition_guard, normalize_messages, request_tools,
)


class Engine:
    def __init__(self, args):
        if args.top_p != 1.:
            raise ValueError("CUDA serving supports temperature and seed, with top_p fixed at 1")
        self.args = args
        self.lock = threading.Lock()
        self.stack = ExitStack()
        try:
            open_kw = {
                "device": args.device,
                "engine": getattr(args, "engine", "auto"),
                "revision": getattr(args, "revision", None),
                "drafter": args.drafter,
            }
            if getattr(args, "codec", "full") != "full":
                open_kw["codec"] = args.codec
            if getattr(args, "global_kv", None) is not None:
                open_kw["global_kv"] = args.global_kv
            if getattr(args, "router_mode", None) is not None:
                open_kw["router_mode"] = args.router_mode
            if getattr(args, "ple_ram_mb", 0.0):
                open_kw["ple_ram_mb"] = args.ple_ram_mb
            self.model, self.tokenizer = self.stack.enter_context(open_model(args.model, **open_kw))
            if not 1 <= args.context <= self.model.context_limit:
                raise ValueError(f"CUDA context must be within [1, {self.model.context_limit}]")
            if getattr(self.model, "engine", None) == "native":
                self.model.warn_native_kv_pressure(args.context)
            self.is_qwen4 = getattr(self.model, "engine", None) == "qwen4"
            if not self.is_qwen4 and getattr(args, "prefill_chunk", -1) not in (-1, None):
                raise ValueError("--prefill-chunk on CUDA requires a Qwen4 model")
            self.ids = {}
            if self.is_qwen4:
                self.eos = set(eos_ids(self.model, self.tokenizer))
                for special_eos in ("<|im_end|>", "<|endoftext|>"):
                    tid = self.tokenizer.convert_tokens_to_ids(special_eos)
                    unk = getattr(self.tokenizer, "unk_token_id", None)
                    if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk):
                        self.eos.add(tid)
            else:
                for key, special in SPECIAL.items():
                    tid = self.tokenizer.convert_tokens_to_ids(special)
                    if not isinstance(tid, int) or tid < 0:
                        raise ValueError(f"tokenizer has no {special}; is this an Inkling-2 model?")
                    self.ids[key] = tid
                self.eos = eos_ids(self.model, self.tokenizer) | {self.ids["eos"]}
            self.drafter = load_drafter(self.model, args.drafter, context=args.context) if args.drafter else None
            self.draft_block_size = getattr(args, "draft_block_size", None) or 2
            cache_n = int(getattr(args, "prompt_cache", 0) or 0)
            cache_dir = getattr(args, "prompt_cache_dir", None)
            if (cache_n > 0 or cache_dir) and getattr(self.model, "engine", None) in ("triton", "qwen4"):
                from runtime_mlx.prompt_cache_disk import CudaPromptCache

                self.prompt_cache = CudaPromptCache(
                    max_entries=max(1, cache_n or 2),
                    cache_dir=cache_dir,
                    max_disk_gb=float(getattr(args, "prompt_cache_gb", 20.0)),
                )
            else:
                self.prompt_cache = None
            # One cache and decode graph for every request (Triton engine). It resumes from earlier requests'
            # state only when prompt caching is on; `prompt_cache` then also keeps other conversations.
            self.session = None
            if getattr(self.model, "engine", None) == "triton":
                from .inkling.session import CudaSession

                self.session = CudaSession(self.model.target, args.context, prompt_cache=self.prompt_cache)
                self.session_reuse = self.prompt_cache is not None
        except BaseException:
            self.stack.close()
            raise

    def close(self):
        with self.lock:
            self.stack.close()

    def tokenize(self, content, add_special=False):
        return self.tokenizer.encode(content, add_special_tokens=add_special)

    def _repeat_guard_enabled(self) -> bool:
        if getattr(self.args, "no_repeat_guard", False):
            return False
        return os.environ.get("LAMQ_REPEAT_GUARD", "1").strip() not in ("0", "false", "no", "off")

    def _render(self, req, *, generation=False):
        messages = normalize_messages(req.get("messages"))
        guard_info = None
        if generation and self._repeat_guard_enabled():
            messages, guard_info = apply_repetition_guard(messages, endpoint=str(req.get("_endpoint", "chat")))
        tools, tool_names = request_tools(req)
        add_generation_prompt = req.get("add_generation_prompt", True)
        if type(add_generation_prompt) is not bool:
            raise RequestError(400, "add_generation_prompt must be a boolean")
        template = req.get("chat_template_kwargs") or {}
        if not isinstance(template, dict):
            raise RequestError(400, "chat_template_kwargs must be an object")
        effort = req.get("reasoning_effort", template.get("reasoning_effort"))
        if isinstance(effort, dict):
            effort = effort.get("effort")
        enable = template.get("enable_thinking")
        if enable is not None and type(enable) is not bool:
            raise RequestError(400, "enable_thinking must be a boolean")
        hard_no_thinking = getattr(self.args, "no_thinking", False) or enable is False
        if hard_no_thinking:
            effort = "none"
        elif effort is None:
            effort = self.args.reasoning_effort
            if enable and effort == "none":
                effort = "low"
        if isinstance(effort, str):
            effort = effort.strip().lower()
            if effort not in EFFORTS:
                raise RequestError(400, "Unknown reasoning effort")
        elif type(effort) not in (float, int) or not 0 <= effort <= 0.99:
            raise RequestError(400, "Reasoning effort must be in [0, 0.99]")
        if getattr(self, "is_qwen4", False):
            effort = _qwen4_effort(effort)
        elif effort == "off":
            effort = "none"
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages, tools=tools or None, tokenize=False, reasoning_effort=effort,
                add_generation_prompt=generation or add_generation_prompt,
            )
        except Exception as error:
            raise RequestError(400, f"chat template error: {error}") from error
        return rendered, tool_names, hard_no_thinking, effort, guard_info

    def render(self, req):
        return self._render(req)[0]

    def prepare(self, req):
        rendered, tool_names, hard_no_thinking, effort, guard_info = self._render(req, generation=True)
        ids = self.tokenize(rendered)
        remaining = self.args.context - len(ids)
        if not ids or remaining < 1:
            raise RequestError(400, "The request exceeds the available context size", "exceed_context_size_error")
        limit = req.get("max_completion_tokens", req.get("max_tokens"))
        if limit is None:
            limit = self.args.max_tokens
        if type(limit) is not int or limit < 1:
            raise RequestError(400, "Completion limit must be a positive integer")
        temperature = req.get("temperature")
        if temperature is None:
            temperature = self.args.temp
        if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
            raise RequestError(400, "Temperature must be in [0, 2]")
        min_p = req.get("min_p")
        if min_p is None:
            min_p = getattr(self.args, "min_p", 0.0)
        if type(min_p) not in (float, int) or not 0 <= min_p <= 1:
            raise RequestError(400, "min_p must be in [0, 1]")
        presence_penalty = req.get("presence_penalty")
        if presence_penalty is None:
            presence_penalty = getattr(self.args, "presence_penalty", 0.0)
        if type(presence_penalty) not in (float, int) or not 0 <= presence_penalty <= 4:
            raise RequestError(400, "presence_penalty must be in [0, 4]")
        if guard_info is not None:
            # One-turn nudge boost so the model escapes repeated-call attractors cleanly.
            temperature = max(float(temperature), 1.0)
            presence_penalty = max(float(presence_penalty), 0.15)
        if req.get("top_p", self.args.top_p) not in (None, 1.) or req.get("top_k") not in (None, 0):
            raise RequestError(400, "CUDA sampling supports temperature, min_p, presence_penalty, and seed")
        seed = req.get("seed")
        if seed is not None and (type(seed) is not int or not -(1 << 63) <= seed < (1 << 64)):
            raise RequestError(400, "Seed must be a 64-bit integer")
        return {
            "ids": ids, "max_tokens": min(limit, remaining), "temperature": temperature,
            "min_p": float(min_p), "presence_penalty": float(presence_penalty), "seed": seed,
            "blocked_token": None if getattr(self, "is_qwen4", False) else (self.ids["thinking"] if hard_no_thinking else None),
            "tool_names": tool_names,
            "effort": effort,
            "use_cache": req.get("cache_prompt", True) is not False,
        }

    def run(self, job, emit, gone):
        if getattr(self, "is_qwen4", False):
            parser = Qwen4OutputParser(self.tokenizer, self.eos, job["tool_names"], starts_in_think=(job.get("effort") != "off"))
        else:
            parser = OutputParser(self.tokenizer, self.ids, job["tool_names"])
        ids = job["ids"]
        count, finish = 0, "length"
        stats = {}
        stream_kw = dict(
            max_tokens=job["max_tokens"], eos_ids=self.eos,
            blocked_token=job["blocked_token"], drafter=self.drafter,
            draft_block_size=self.draft_block_size, temperature=job["temperature"],
            min_p=job.get("min_p", 0.0), presence_penalty=job.get("presence_penalty", 0.0),
            no_penalty=sorted(self.eos | set(self.ids.values())),
            seed=job["seed"],
        )
        if self.session is not None:
            stream_kw["session"] = self.session
            stream_kw["use_cache"] = self.session_reuse and job.get("use_cache", True)
            stream_kw["stats_out"] = stats
            stream_kw["check_cancelled"] = gone
        elif self.prompt_cache is not None and job.get("use_cache", True):
            stream_kw["prompt_cache"] = self.prompt_cache
            stream_kw["stats_out"] = stats
        if getattr(self, "is_qwen4", False):
            stream_kw["prefill_chunk"] = getattr(self.args, "prefill_chunk", -1)
        with self.lock:
            if gone():
                raise ClientGone()
            with closing(stream_tokens(self.model, ids, **stream_kw)) as tokens:
                for count, token in enumerate(tokens, 1):
                    if gone():
                        raise ClientGone()
                    # A model may configure additional end-of-turn tokens.
                    fed = token if getattr(self, "is_qwen4", False) else (self.ids["eos"] if token in self.eos else token)
                    for event in parser.feed(fed):
                        emit(*event)
                    if parser.done or count >= job["max_tokens"]:
                        break
                if gone():
                    raise ClientGone()
            for event in parser.close():
                emit(*event)
            if parser.done:
                finish = parser.finish
        cached = int(stats.get("prompt_cached_tokens", 0) or 0)
        return {"prompt_tokens": len(ids), "completion_tokens": count, "total_tokens": len(ids) + count,
                "prompt_tokens_details": {"cached_tokens": cached}}, finish

    def warmup(self):
        for temperature in (0., 0.7):
            job = self.prepare({"messages": [{"role": "user", "content": "Say OK."}],
                                "max_tokens": 4, "temperature": temperature})
            self.run(job, lambda *_: None, lambda: False)
