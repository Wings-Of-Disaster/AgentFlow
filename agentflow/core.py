#!/usr/bin/env python3
"""
AgentFlow execution primitives (Python).

The paper controller is PaperRunner in paper_experiments.py. It uses these
schema, repair, execution and usage primitives with the lossless archive and
cost-gated context builder in context.py. ContextBuilder below stores complete
raw messages for controllers that supply their own context policy.

Implemented paper mechanisms:
  L1 Prevention
    - schema flattening for deep/wide tool schemas
    - immutable system prefix + append-only log
    - lossless observations and exact-result references in the paper controller
  L2 Repair
    - scavenge leaked tool calls from reasoning/content, including DSML and JSON
    - bracket-stack repair for truncated JSON arguments
    - sliding-window repeated-call storm breaker
  L3 Adaptation
    - turn-local recovery model selection
    - local structured compaction with size and amortized-cost gates
    - provider-aware cache metric extraction

The benchmark can optionally inject controlled failures so layer ablations test
specific mechanisms instead of waiting for stochastic model failures.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Literal

try:
    from .workflows import CATALOG, Requirements, validate_workflow
except ImportError:
    from workflows import CATALOG, Requirements, validate_workflow

PROVIDER_BASE_URLS = {
    "deepseek": "https://api.deepseek.com/v1",
    "openai": "https://api.openai.com/v1",
    # Anthropic/Gemini native APIs do not share one stable OpenAI-compatible
    # tool-call surface. Use these through an OpenAI-compatible gateway/proxy
    # unless your provider account exposes an OpenAI-compatible endpoint.
    "anthropic": "",
    "gemini": "",
}

PROVIDER_KEY_ENVS = {
    "deepseek": ("DEEPSEEK_API_KEY", "AGENTFLOW_API_KEY"),
    "openai": ("OPENAI_API_KEY", "AGENTFLOW_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY", "AGENTFLOW_API_KEY", "OPENAI_API_KEY"),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "AGENTFLOW_API_KEY", "OPENAI_API_KEY"),
}

DEFAULT_PROVIDER = os.environ.get("AGENTFLOW_PROVIDER", "deepseek")
DEFAULT_MODEL = os.environ.get("AGENTFLOW_MODEL", "deepseek-flash")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
CacheSemantics = Literal["prefix-exact", "prefix-chunked", "explicit-breakpoint", "explicit-cache", "unknown"]


def resolve_api_key(provider: str, explicit_env: str | None = None) -> str:
    names = (explicit_env,) if explicit_env else PROVIDER_KEY_ENVS.get(provider, ("AGENTFLOW_API_KEY", "OPENAI_API_KEY"))
    for name in names:
        if name and os.environ.get(name):
            return os.environ[name]
    return ""


@dataclass
class LayerConfig:
    l1_prevention: bool = True
    l2_repair: bool = True
    l3_adaptation: bool = True

    @property
    def label(self) -> str:
        active = []
        if self.l1_prevention:
            active.append("L1")
        if self.l2_repair:
            active.append("L2")
        if self.l3_adaptation:
            active.append("L3")
        return "+".join(active) if active else "None"


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    cache_creation_tokens: int = 0
    available: bool = True
    cache_available: bool = True
    accounting_valid: bool = True

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_ratio(self) -> float:
        denom = self.cache_hit_tokens + self.cache_miss_tokens
        return self.cache_hit_tokens / denom if denom else 0.0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cache_hit_tokens += other.cache_hit_tokens
        self.cache_miss_tokens += other.cache_miss_tokens
        self.cache_creation_tokens += other.cache_creation_tokens
        self.available = self.available and other.available
        self.cache_available = self.cache_available and other.cache_available
        self.accounting_valid = self.accounting_valid and other.accounting_valid


@dataclass
class RepairStats:
    scavenged: int = 0
    truncations_fixed: int = 0
    storms_broken: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.scavenged + self.truncations_fixed + self.storms_broken

    def add(self, other: "RepairStats") -> None:
        self.scavenged += other.scavenged
        self.truncations_fixed += other.truncations_fixed
        self.storms_broken += other.storms_broken
        self.notes.extend(other.notes)


@dataclass
class FailureStats:
    call_leakage: int = 0
    json_truncation: int = 0
    schema_dropout: int = 0
    call_storm: int = 0
    context_degradation: int = 0
    tool_errors: int = 0

    @property
    def total(self) -> int:
        return (
            self.call_leakage
            + self.json_truncation
            + self.schema_dropout
            + self.call_storm
            + self.context_degradation
            + self.tool_errors
        )

    def add(self, other: "FailureStats") -> None:
        self.call_leakage += other.call_leakage
        self.json_truncation += other.json_truncation
        self.schema_dropout += other.schema_dropout
        self.call_storm += other.call_storm
        self.context_degradation += other.context_degradation
        self.tool_errors += other.tool_errors


@dataclass
class TurnReport:
    turn: int
    model: str
    prompt_tokens: int
    completion_tokens: int
    cache_hit_tokens: int
    cache_miss_tokens: int
    cache_hit_ratio: float
    tool_calls: int
    repair: RepairStats
    failures: FailureStats
    latency_ms: float
    compacted: bool = False
    escalated: bool = False
    retries: int = 0


@dataclass
class FaultProfile:
    call_leakage: float = 0.0
    json_truncation: float = 0.0
    schema_dropout: float = 0.0
    call_storm: float = 0.0
    context_degradation_turn: int | None = None
    seed: int = 0

    @classmethod
    def none(cls) -> "FaultProfile":
        return cls()

    @classmethod
    def realistic(cls, seed: int = 0) -> "FaultProfile":
        return cls(
            call_leakage=0.08,
            json_truncation=0.04,
            schema_dropout=0.15,
            call_storm=0.05,
            context_degradation_turn=18,
            seed=seed,
        )


class OpenAICompatClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        provider: str = DEFAULT_PROVIDER,
        api_key_env: str | None = None,
        timeout: int = 180,
        thinking: str = "disabled",
        reasoning_effort: str = "high",
    ):
        self.provider = provider
        self.api_key = api_key or resolve_api_key(provider, api_key_env)
        self.base_url = (base_url or os.environ.get("AGENTFLOW_BASE_URL") or PROVIDER_BASE_URLS.get(provider, "")).rstrip("/")
        self.timeout = timeout
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        if not self.api_key:
            envs = ", ".join(PROVIDER_KEY_ENVS.get(provider, ("AGENTFLOW_API_KEY",)))
            raise RuntimeError(f"No API key found for provider={provider}. Set one of: {envs}; or pass --api-key-env.")
        if not self.base_url:
            raise RuntimeError(
                f"No OpenAI-compatible base URL configured for provider={provider}. "
                "Pass --base-url or set AGENTFLOW_BASE_URL."
            )

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.provider == "deepseek":
            payload["thinking"] = {"type": self.thinking}
            if self.thinking == "enabled":
                payload.pop("temperature")
                payload["reasoning_effort"] = self.reasoning_effort
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        req = urllib.request.Request(
            f"{self.base_url if self.base_url.endswith('/v1') else self.base_url + '/v1'}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with OPENER.open(req, timeout=self.timeout) as response:
                result = json.load(response)
            if not isinstance(result, dict) or not result.get("choices"):
                raise RuntimeError("Endpoint returned no completion choices")
            return result
        except urllib.error.HTTPError as exc:
            # Do not print provider bodies or headers: gateways can echo credentials.
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Model endpoint transport failure ({type(exc).__name__})") from None


def usage_from_response(resp: dict[str, Any], provider: str = "deepseek") -> Usage:
    raw = resp.get("usage", resp.get("usageMetadata", {})) or {}
    prompt = int(raw.get("prompt_tokens", raw.get("input_tokens", raw.get("promptTokenCount", 0))) or 0)
    completion = int(raw.get("completion_tokens", raw.get("output_tokens", raw.get("candidatesTokenCount", 0))) or 0)
    if provider == "openai":
        hit = int(((raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0)
    elif provider == "anthropic":
        hit = int(raw.get("cache_read_input_tokens", raw.get("prompt_cache_hit_tokens", 0)) or 0)
    elif provider == "gemini":
        hit = int(raw.get("cachedContentTokenCount", raw.get("prompt_cache_hit_tokens", 0)) or 0)
    else:
        hit = int(raw.get("prompt_cache_hit_tokens", 0) or 0)
    miss = int(raw.get("prompt_cache_miss_tokens", max(0, prompt - hit)) or 0)
    creation = int(raw.get("cache_creation_input_tokens", 0) or 0)
    available = any(k in raw for k in ("prompt_tokens", "input_tokens", "promptTokenCount")) and any(k in raw for k in ("completion_tokens", "output_tokens", "candidatesTokenCount"))
    cache_available = any(k in raw for k in ("prompt_cache_hit_tokens", "cache_read_input_tokens", "cachedContentTokenCount")) or "cached_tokens" in (raw.get("prompt_tokens_details") or {})
    valid = min(prompt, completion, hit, miss, creation) >= 0 and hit <= prompt and hit + miss == prompt
    return Usage(prompt, completion, hit, miss, creation, available, cache_available, valid)


class ContextBuilder:
    def __init__(
        self,
        system_prompt: str,
        layers: LayerConfig,
        semantics: CacheSemantics = "prefix-exact",
        max_context_tokens: int = 12000,
        max_result_chars: int = 4000,
        context_strategy: str = "agentflow",
        compaction_policy: str | None = None,
    ):
        if compaction_policy not in (None, "budgeted_state"):
            raise ValueError("Unknown compaction policy")
        self.compaction_policy = compaction_policy
        if context_strategy != "agentflow":
            raise ValueError("Only deterministic request construction is supported")
        self.system_prompt = system_prompt
        self.layers = layers
        self.semantics = semantics
        self.max_context_tokens = max_context_tokens
        self.max_result_chars = max_result_chars
        self.context_strategy = context_strategy
        self.log: list[dict[str, Any]] = []
        self.compactions = 0
        self.preserved_prefix_tokens = 0

    def append_user(self, content: str) -> None:
        self.log.append({"role": "user", "content": content})

    def append_assistant(self, message: dict[str, Any]) -> None:
        keep = {"role": "assistant", "content": message.get("content", "") or ""}
        if message.get("tool_calls"):
            keep["tool_calls"] = message["tool_calls"]
        reasoning = message.get("reasoning_content")
        if reasoning is not None:
            keep["reasoning_content"] = reasoning
        self.log.append(keep)

    def append_tool(self, call: dict[str, Any], result: str) -> None:
        content = result
        self.log.append({
            "role": "tool",
            "tool_call_id": call.get("id", "call_missing"),
            "name": call.get("function", {}).get("name", "unknown"),
            "content": content,
        })

    def messages(self, turn: int) -> list[dict[str, Any]]:
        from .protocol import validate_pairs
        messages = [{"role": "system", "content": self.system_prompt}] + list(self.log)
        validate_pairs(messages)
        return messages

    def maybe_compact(self) -> bool:
        # Derived controllers implement their own context policy.
        return False


def heal_tool_pairs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep outgoing chat history valid after compaction.

    OpenAI-compatible APIs reject assistant.tool_calls that are not followed by
    matching tool messages, and also reject stray tool messages. Compaction can
    split those pairs; this pass preserves valid pairs and degrades broken
    assistant tool-call messages into plain assistant content.
    """
    out: list[dict[str, Any]] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") == "tool":
            i += 1
            continue
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            calls = msg.get("tool_calls") or []
            needed = {c.get("id") for c in calls if c.get("id")}
            j = i + 1
            tool_msgs = []
            seen = set()
            while j < len(messages) and messages[j].get("role") == "tool":
                tid = messages[j].get("tool_call_id")
                if tid in needed and tid not in seen:
                    tool_msgs.append(messages[j])
                    seen.add(tid)
                j += 1
            if needed and seen == needed:
                out.append(msg)
                out.extend(tool_msgs)
            else:
                degraded = {k: v for k, v in msg.items() if k != "tool_calls"}
                note = f"[Dropped {len(calls)} unpaired tool call(s) after context compaction]"
                degraded["content"] = ((degraded.get("content") or "") + "\n" + note).strip()
                out.append(degraded)
            i = j
            continue
        out.append(msg)
        i += 1
    return out


def schema_leaf_count(schema: dict[str, Any]) -> int:
    if schema.get("type") == "object" and schema.get("properties"):
        return sum(schema_leaf_count(v) for v in schema["properties"].values())
    if schema.get("type") == "array" and schema.get("items"):
        return schema_leaf_count(schema["items"])
    return 1


def schema_depth(schema: dict[str, Any]) -> int:
    if schema.get("type") == "object" and schema.get("properties"):
        return 1 + max((schema_depth(v) for v in schema["properties"].values()), default=0)
    if schema.get("type") == "array" and schema.get("items"):
        return 1 + schema_depth(schema["items"])
    return 0


def flatten_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    params = tool["function"].get("parameters") or {"type": "object", "properties": {}}
    if schema_leaf_count(params) <= 10 and schema_depth(params) <= 2:
        return tool
    flat_props: dict[str, Any] = {}
    required: list[str] = []

    def walk(prefix: str, node: dict[str, Any], required_path: bool) -> None:
        if node.get("type") == "object" and node.get("properties"):
            req = set(node.get("required") or [])
            for key, child in node["properties"].items():
                walk(f"{prefix}.{key}" if prefix else key, child, required_path and key in req)
        else:
            flat_props[prefix] = node
            if required_path:
                required.append(prefix)

    walk("", params, True)
    out = json.loads(json.dumps(tool))
    out["function"]["parameters"] = {"type": "object", "properties": flat_props, "required": required}
    return out


def nest_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in args.items():
        cur = out
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value
    return out


class ToolRepair:
    def __init__(self, allowed_names: set[str], storm_threshold: int = 3):
        self.allowed_names = allowed_names
        self.storm_threshold = storm_threshold
        self.recent: list[tuple[str, str]] = []

    def reset(self) -> None:
        self.recent.clear()

    def process(self, calls: list[dict[str, Any]], content: str, reasoning: str | None) -> tuple[list[dict[str, Any]], RepairStats, FailureStats]:
        stats = RepairStats()
        failures = FailureStats()
        merged = list(calls or [])
        seen = {call_signature(c) for c in merged}
        text = (reasoning or "") + "\n" + (content or "")
        for call in self._scavenge(text):
            sig = call_signature(call)
            if sig not in seen:
                merged.append(call)
                seen.add(sig)
                stats.scavenged += 1
                failures.call_leakage += 1

        fixed: list[dict[str, Any]] = []
        for call in merged:
            fn = call.setdefault("function", {})
            args = fn.get("arguments", "{}") or "{}"
            if not isinstance(args, str):
                args = json.dumps(args)
            repaired, changed = repair_json(args)
            if changed:
                stats.truncations_fixed += 1
                failures.json_truncation += 1
                stats.notes.append(f"repaired truncated JSON for {fn.get('name')}")
            fn["arguments"] = repaired
            fixed.append(call)

        filtered = []
        for call in fixed:
            sig = call_signature(call)
            count = sum(1 for item in self.recent if item == sig)
            if count >= self.storm_threshold - 1:
                stats.storms_broken += 1
                failures.call_storm += 1
                stats.notes.append(f"storm broken: {sig[0]}")
                continue
            self.recent.append(sig)
            self.recent = self.recent[-8:]
            filtered.append(call)
        return filtered, stats, failures

    def _scavenge(self, text: str) -> list[dict[str, Any]]:
        out = []
        if len(text) > 100_000:
            return out
        out.extend(iter_dsml_calls(text, self.allowed_names, limit=4))
        if len(out) >= 4:
            return out[:4]
        for obj in iter_json_objects(strip_dsml_blocks(text)):
            try:
                parsed = json.loads(obj)
            except Exception:
                continue
            call = coerce_tool_call(parsed, self.allowed_names)
            if call:
                out.append(call)
                if len(out) >= 4:
                    break
        return out


def iter_dsml_calls(text: str, allowed: set[str], limit: int = 4) -> list[dict[str, Any]]:
    calls = []
    invoke_re = re.compile(r'<[｜|]DSML[｜|]invoke\s+name="([^"]+)">([\s\S]*?)</[｜|]DSML[｜|]invoke>')
    param_re = re.compile(r'<[｜|]DSML[｜|]parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?\s*>([\s\S]*?)</[｜|]DSML[｜|]parameter>')
    for match in invoke_re.finditer(text):
        name, body = match.group(1), match.group(2)
        if name not in allowed:
            continue
        args: dict[str, Any] = {}
        for pm in param_re.finditer(body):
            key, is_string, raw = pm.group(1), pm.group(2), pm.group(3).strip()
            if is_string == "false":
                try:
                    args[key] = json.loads(raw)
                except Exception:
                    args[key] = raw
            else:
                args[key] = raw
        calls.append({"type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
        if len(calls) >= limit:
            break
    return calls


def strip_dsml_blocks(text: str) -> str:
    text = re.sub(r'<[｜|]DSML[｜|]function_calls>[\s\S]*?</[｜|]DSML[｜|]function_calls>', '', text)
    return re.sub(r'<[｜|]DSML[｜|]invoke\s+[^>]*>[\s\S]*?</[｜|]DSML[｜|]invoke>', '', text)


def iter_json_objects(text: str):
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        in_str = False
        esc = False
        for j in range(i, len(text)):
            c = text[j]
            if esc:
                esc = False
                continue
            if in_str:
                if c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    yield text[i:j + 1]
                    break


def coerce_tool_call(parsed: Any, allowed: set[str]) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None
    if isinstance(parsed.get("tool_calls"), list) and parsed["tool_calls"]:
        return coerce_tool_call(parsed["tool_calls"][0], allowed)
    if parsed.get("type") == "function" and isinstance(parsed.get("function"), dict):
        name = parsed["function"].get("name")
        if name in allowed:
            args = parsed["function"].get("arguments", {})
            return {"type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
    name = parsed.get("name")
    if name in allowed:
        args = parsed.get("arguments", parsed.get("args", {}))
        return {"type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
    return None


def repair_json(text: str) -> tuple[str, bool]:
    try:
        json.loads(text)
        return text, False
    except Exception:
        pass
    s = text.rstrip()
    s = re.sub(r",\s*$", "", s)
    if re.search(r'"\s*:\s*$', s):
        s += " null"
    stack: list[str] = []
    in_str = False
    esc = False
    for c in s:
        if esc:
            esc = False
            continue
        if in_str:
            if c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "[{":
            stack.append(c)
        elif c == "]" and stack and stack[-1] == "[":
            stack.pop()
        elif c == "}" and stack and stack[-1] == "{":
            stack.pop()
    if in_str:
        s += '"'
    while stack:
        s += "]" if stack.pop() == "[" else "}"
    try:
        json.loads(s)
        return s, True
    except Exception:
        return text, False


def call_signature(call: dict[str, Any]) -> tuple[str, str]:
    fn = call.get("function", {})
    return str(fn.get("name", "")), stable_json_string(fn.get("arguments", ""))


def stable_json_string(value: Any) -> str:
    if isinstance(value, str):
        try:
            return json.dumps(json.loads(value), sort_keys=True)
        except Exception:
            return value
    return json.dumps(value, sort_keys=True)


class FailureInjector:
    """Exogenous per-turn/request schedule, independent of configuration and eligibility."""
    def __init__(self, profile: FaultProfile, enabled: bool):
        self.profile = profile
        self.enabled = enabled
        self.last_event: dict[str, Any] = {}
        self.rounds: dict[int, int] = {}

    def mutate_response(self, msg: dict[str, Any], turn: int, tools_flattened: bool) -> tuple[dict[str, Any], FailureStats]:
        failures = FailureStats()
        slot = self.rounds.get(turn, 0)
        self.rounds[turn] = slot + 1
        rng = random.Random(run_id_seed(self.profile.seed, turn, slot))
        selected = {
            "call_leakage": rng.random() < self.profile.call_leakage,
            "json_truncation": rng.random() < self.profile.json_truncation,
            "schema_dropout": rng.random() < self.profile.schema_dropout,
            "call_storm": rng.random() < self.profile.call_storm,
            "context_degradation": bool(self.profile.context_degradation_turn and turn >= self.profile.context_degradation_turn and rng.random() < 0.10),
        }
        calls = msg.get("tool_calls") or []
        args_text = calls[0].get("function", {}).get("arguments", "") if calls else ""
        try:
            args = json.loads(args_text)
            has_steps = isinstance(args, dict) and ("workflow.steps" in args or isinstance(args.get("workflow"), dict) and "steps" in args["workflow"])
        except (ValueError, TypeError):
            has_steps = False
        eligible = {"call_leakage": bool(calls), "json_truncation": isinstance(args_text, str) and args_text.endswith("}"),
                    "schema_dropout": has_steps, "call_storm": bool(calls), "context_degradation": True}
        self.last_event = {"turn": turn, "slot": slot, "enabled": self.enabled, "scheduled": selected, "eligible": eligible, "applied": []}
        out = copy.deepcopy(msg)
        if not self.enabled:
            return out, failures
        calls = out.get("tool_calls") or []
        # Apply one mutation per response, with explicit unexposed opportunities.
        kind = next((name for name, yes in selected.items() if yes), None)
        if kind == "context_degradation":
            out["content"] = "I cannot determine the earlier service choices."
            out["tool_calls"] = []
        elif not calls:
            return out, failures
        elif kind == "call_leakage":
            out["content"] = (out.get("content") or "") + "\n" + json.dumps(calls[0])
            out["tool_calls"] = []
        elif kind == "json_truncation":
            text = calls[0].get("function", {}).get("arguments", "{}")
            if not isinstance(text, str) or not text.endswith("}"):
                return out, failures
            calls[0]["function"]["arguments"] = text[:-1]
        elif kind == "schema_dropout":
            try:
                args = json.loads(calls[0]["function"]["arguments"])
                if isinstance(args.get("workflow"), dict) and "steps" in args["workflow"]:
                    del args["workflow"]["steps"]
                elif "workflow.steps" in args:
                    del args["workflow.steps"]
                else:
                    return out, failures
                calls[0]["function"]["arguments"] = json.dumps(args)
            except (ValueError, KeyError, TypeError, AttributeError):
                return out, failures
        elif kind == "call_storm":
            out["tool_calls"] = [copy.deepcopy(calls[0]) for _ in range(3)]
        else:
            return out, failures
        setattr(failures, kind, 1)
        self.last_event["applied"] = [kind]
        return out, failures


class MockServiceTools:
    required = ["auth", "payment", "inventory", "shipping", "notify"]

    def __init__(self, requirements: Requirements | None = None):
        self.requirements = requirements or Requirements()
        self.files: dict[str, str] = {}
        self.catalog = copy.deepcopy(CATALOG)

    def specs(self, flatten: bool = True) -> list[dict[str, Any]]:
        specs = [
            {"type": "function", "function": {"name": "search_service", "description": "Search the service catalog by capability.", "parameters": {"type": "object", "properties": {"capability": {"type": "string"}}, "required": ["capability"]}}},
            {"type": "function", "function": {"name": "compose_workflow", "description": "Compose a workflow from service names and constraints.", "parameters": {"type": "object", "properties": {"workflow": {"type": "object", "properties": {"name": {"type": "string"}, "steps": {"type": "array", "items": {"type": "string"}}, "compensation": {"type": "array", "items": {"type": "string", "enum": ["refund_payment", "release_inventory"]}}, "constraints": {"type": "object", "properties": {"max_cost": {"type": "number"}, "min_sla": {"type": "number"}, "region": {"type": "string"}, "retry": {"type": "object", "properties": {"attempts": {"type": "integer", "minimum": 1}, "backoff": {"type": "string"}}}}}}, "required": ["name", "steps"]}}, "required": ["workflow"]}}},
            {"type": "function", "function": {"name": "write_artifact", "description": "Write an orchestration artifact to the mock workspace.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
            {"type": "function", "function": {"name": "validate_workflow", "description": "Validate the composed workflow and return pass/fail diagnostics.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        ]
        return [flatten_tool_schema(s) for s in specs] if flatten else specs

    def dispatch(self, name: str, args_json: str, nest_flat_args: bool = True) -> tuple[str, bool]:
        try:
            args = json.loads(args_json or "{}")
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be an object")
            if nest_flat_args and isinstance(args, dict) and any("." in k for k in args):
                args = nest_args(args)
        except Exception as exc:
            return json.dumps({"error": f"invalid args: {exc}"}), True
        try:
            if name == "search_service":
                q = str(args.get("capability", "")).lower()
                hits = {k: v for k, v in self.catalog.items() if q in k or q in v["endpoint"]}
                return json.dumps({"matches": hits or self.catalog}), False
            if name == "compose_workflow":
                workflow = args.get("workflow", args)
                artifact = json.dumps({"workflow": workflow}, indent=2)
                self.files["checkout_flow.json"] = artifact
                validation = validate_workflow(artifact, self.requirements, self.catalog)
                return json.dumps(validation.__dict__), not validation.ok
            if name == "write_artifact":
                self.files[str(args["path"])] = str(args["content"])
                return json.dumps({"ok": True, "path": args["path"], "bytes": len(str(args["content"]))}), False
            if name == "validate_workflow":
                content = self.files.get(str(args["path"]), "")
                validation = validate_workflow(content, self.requirements, self.catalog)
                return json.dumps(validation.__dict__), not validation.ok
            return json.dumps({"error": f"unknown tool {name}"}), True
        except Exception as exc:
            return json.dumps({"error": str(exc)}), True

    def validate_artifact_text(self, content: str) -> bool:
        return validate_workflow(content, self.requirements, self.catalog).ok

    def task_success(self) -> bool:
        return self.validate_artifact_text(self.files.get("checkout_flow.json", ""))


class AgentFlowRunner:
    def __init__(
        self,
        client: OpenAICompatClient,
        tools: MockServiceTools,
        layers: LayerConfig,
        system_prompt: str,
        model: str = DEFAULT_MODEL,
        escalation_model: str | None = None,
        provider: str = "deepseek",
        fault_profile: FaultProfile | None = None,
        inject_failures: bool = False,
        context_strategy: str = "agentflow",
        compaction_policy: str | None = None,
        max_context_tokens: int = 12000,
        max_result_chars: int = 4000,
        max_output_tokens: int = 500,
        pricing: dict[str, Any] | None = None,
        input_token_limit: int = 1048576,
        emit: Any = None,
    ):
        self.max_output_tokens = max_output_tokens
        self.emit = emit or (lambda event: None)
        self.client = client
        self.tools = tools
        self.layers = layers
        self.model = model
        self.escalation_model = escalation_model or model
        self.provider = provider
        self.semantics = "prefix-exact" if provider == "deepseek" else "unknown"
        self.tool_specs = tools.specs(flatten=layers.l1_prevention)
        self.budgeted_context = compaction_policy == 'budgeted_state'
        if self.budgeted_context:
            from .context import BudgetedContextBuilder
            self.context = BudgetedContextBuilder(system_prompt, layers,
                semantics=self.semantics, context_strategy=context_strategy,
                max_context_tokens=max_context_tokens, max_result_chars=max_result_chars,
                tools=self.tool_specs, pricing=pricing,
                max_prompt_tokens=input_token_limit-max_output_tokens)
        else:
            self.context = ContextBuilder(system_prompt, layers, semantics=self.semantics, context_strategy=context_strategy, compaction_policy=compaction_policy, max_context_tokens=max_context_tokens, max_result_chars=max_result_chars)
        self.repair = ToolRepair({s["function"]["name"] for s in tools.specs(flatten=False)})
        self.injector = FailureInjector(fault_profile or FaultProfile.none(), inject_failures)
        self.usage = Usage()
        self.repair_stats = RepairStats()
        self.failure_stats = FailureStats()
        self.turn_reports: list[TurnReport] = []
        self.escalated_turns = 0
        self.retries = 0

    def run_turn(self, user_msg: str, turn: int, max_tool_rounds: int = 4) -> str:
        self.context.append_user(user_msg)
        self.repair.reset()
        final = ""
        escalated = False
        compacted = False if self.budgeted_context else self.context.maybe_compact()
        turn_usage = Usage()
        turn_repair = RepairStats()
        turn_failures = FailureStats()
        turn_tool_calls = 0
        t0 = time.monotonic()
        turn_retries = self.retries

        for round_idx in range(max_tool_rounds + 1):
            if self.budgeted_context:
                # Inspect the full request again after every tool round.
                decision_start = len(self.context.decisions)
                compacted = self.context.maybe_compact() or compacted
                for decision in self.context.decisions[decision_start:]:
                    self.emit({'type': 'context_decision', 'turn': turn,
                               'round': round_idx, **decision})
            model = self.escalation_model if escalated else self.model
            request_messages = self.context.messages(turn)
            resp = self.client.chat(
                model=model,
                messages=request_messages,
                tools=self.tool_specs,
                max_tokens=self.max_output_tokens,
                temperature=0.1,
            )
            usage = usage_from_response(resp, self.provider)
            if self.budgeted_context and usage.available:
                self.context.observe_prompt_usage(request_messages, usage.prompt_tokens)
            self.usage.add(usage)
            turn_usage.add(usage)
            self.emit({"type": "usage", "turn": turn, "round": round_idx, "model": model, "usage": usage.__dict__})
            msg = ((resp.get("choices") or [{}])[0].get("message") or {})
            msg, injected = self.injector.mutate_response(msg, turn, tools_flattened=self.layers.l1_prevention)
            self.emit({"type": "fault_exposure", **self.injector.last_event})
            final = msg.get("content", "") or ""
            calls = msg.get("tool_calls", []) or []

            if self.layers.l2_repair:
                calls, stats, repaired_failures = self.repair.process(calls, final, msg.get("reasoning_content"))
                self.repair_stats.add(stats)
                turn_repair.add(stats)
                # Detected events and injected exposures have separate records.
                turn_failures.call_leakage += repaired_failures.call_leakage
                turn_failures.json_truncation += repaired_failures.json_truncation
                turn_failures.call_storm += repaired_failures.call_storm
                self.failure_stats.add(repaired_failures)
                if self.layers.l3_adaptation and stats.total > 0 and not escalated:
                    escalated = True
                    self.escalated_turns += 1

            for idx, call in enumerate(calls):
                call["id"] = f"call_{turn}_{round_idx}_{idx}"
                call.setdefault("type", "function")

            self.context.append_assistant({**msg, "tool_calls": calls})
            if not calls:

                break

            for call in calls:
                name = call.get("function", {}).get("name", "")
                args = call.get("function", {}).get("arguments", "{}")
                result, is_error = self.tools.dispatch(name, args, nest_flat_args=self.layers.l1_prevention)
                turn_tool_calls += 1
                self.emit({"type": "tool", "turn": turn, "call": copy.deepcopy(call), "result": result, "error": is_error})
                if is_error:
                    turn_failures.tool_errors += 1
                    self.failure_stats.tool_errors += 1
                    if self.layers.l3_adaptation and not escalated:
                        escalated = True
                        self.escalated_turns += 1
                        self.retries += 1
                if self.budgeted_context:
                    self.context.append_tool(call, result, is_error=is_error)
                else:
                    self.context.append_tool(call, result)
                if self.budgeted_context and self.context.last_result_reference:
                    self.emit({'type': 'tool_result_reference', 'turn': turn,
                               **self.context.last_result_reference})

        self.turn_reports.append(TurnReport(
            turn=turn,
            model=self.escalation_model if escalated else self.model,
            prompt_tokens=turn_usage.prompt_tokens,
            completion_tokens=turn_usage.completion_tokens,
            cache_hit_tokens=turn_usage.cache_hit_tokens,
            cache_miss_tokens=turn_usage.cache_miss_tokens,
            cache_hit_ratio=turn_usage.cache_hit_ratio,
            tool_calls=turn_tool_calls,
            repair=turn_repair,
            failures=turn_failures,
            latency_ms=(time.monotonic() - t0) * 1000,
            compacted=compacted,
            escalated=escalated,
            retries=self.retries - turn_retries,
        ))
        return final

    def summary(self) -> dict[str, Any]:
        return {
            "layers": self.layers.label,
            "provider": self.provider,
            "semantics": self.semantics,
            "task_success": self.tools.task_success(),
            "total_prompt_tokens": self.usage.prompt_tokens,
            "total_completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.total_tokens,
            "cache_hit_tokens": self.usage.cache_hit_tokens,
            "cache_miss_tokens": self.usage.cache_miss_tokens,
            "cache_creation_tokens": self.usage.cache_creation_tokens,
            "cache_hit_ratio": round(self.usage.cache_hit_ratio, 4) if self.usage.cache_available else None,
            "usage_available": self.usage.available,
            "cache_usage_available": self.usage.cache_available,
            "accounting_valid": self.usage.accounting_valid,
            "failure_total": self.failure_stats.total,
            "tool_errors": self.failure_stats.tool_errors,
            "call_leakage": self.failure_stats.call_leakage,
            "json_truncation": self.failure_stats.json_truncation,
            "schema_dropout": self.failure_stats.schema_dropout,
            "call_storm": self.failure_stats.call_storm,
            "context_degradation": self.failure_stats.context_degradation,
            "repairs": self.repair_stats.total,
            "scavenged": self.repair_stats.scavenged,
            "truncations_fixed": self.repair_stats.truncations_fixed,
            "storms_broken": self.repair_stats.storms_broken,
            "compactions": self.context.compactions,
            "preserved_prefix_tokens": self.context.preserved_prefix_tokens,
            "escalated_turns": self.escalated_turns,
            "retries": self.retries,
            "turns": [turn_to_dict(r) for r in self.turn_reports],
        }


def turn_to_dict(r: TurnReport) -> dict[str, Any]:
    out = r.__dict__.copy()
    out["repair"] = r.repair.__dict__
    out["failures"] = r.failures.__dict__
    return out


def run_id_seed(*parts: Any) -> int:
    digest = hashlib.sha256("::".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16)
