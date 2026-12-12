"""Bounded JSON-content inference adapters; neither adapter executes tools.

The HTTP adapter is an OpenAI-compatible client, not evidence that vLLM ran.
The local adapter loads only verified, already downloaded Qwen assets on CUDA.
Runtime policy owns action/schema validation; these adapters validate transport
and JSON syntax. No automatic retries, online downloads, or CPU fallback.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import time
from urllib import error, parse, request


MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


class BackendError(RuntimeError):
    """Safe stable code; never embeds a URL, credential, or server error body."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _finite_json(value, depth=0):
    if depth > 32:
        raise BackendError("JSON_DEPTH_LIMIT")
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise BackendError("INVALID_JSON_VALUE") from None
        return
    if value is None or type(value) in (bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _finite_json(item, depth + 1)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _finite_json(item, depth + 1)
        return
    raise BackendError("INVALID_JSON_VALUE")


def _json_bytes(value):
    _finite_json(value)
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeError, RecursionError):
        raise BackendError("INVALID_JSON_VALUE") from None


def _strict_object(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise BackendError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    def bad_constant(_):
        raise BackendError("INVALID_JSON_VALUE")

    try:
        result = json.loads(text, object_pairs_hook=pairs, parse_constant=bad_constant)
    except (ValueError, TypeError, RecursionError):
        raise BackendError("INVALID_JSON") from None
    _finite_json(result)
    if type(result) is not dict:
        raise BackendError("JSON_OBJECT_REQUIRED")
    return result


def _integer(value, minimum, maximum, name):
    if type(value) is not int or not minimum <= value <= maximum:
        raise BackendError("INVALID_" + name)
    return value


def _inputs(messages, tools, phase):
    if phase not in ("plan", "execute"):
        raise BackendError("INVALID_PHASE")
    if type(messages) is not list or not 1 <= len(messages) <= 128:
        raise BackendError("INVALID_MESSAGES")
    for message in messages:
        if (type(message) is not dict or
                message.get("role") not in ("system", "user", "assistant", "tool") or
                type(message.get("content")) is not str or "tool_calls" in message):
            raise BackendError("INVALID_MESSAGES")
    if type(tools) is not list or len(tools) > 32:
        raise BackendError("INVALID_TOOLS")
    for tool in tools:
        if (type(tool) is not dict or tool.get("type") != "function" or
                type(tool.get("function")) is not dict):
            raise BackendError("INVALID_TOOLS")
    encoded = _json_bytes({"messages": messages, "tools": tools, "phase": phase})
    if len(encoded) > 262144:
        raise BackendError("INPUT_SIZE_LIMIT")
    # The round trip also prevents caller mutation while a request is running.
    copied = json.loads(encoded)
    return copied["messages"], copied["tools"], hashlib.sha256(encoded).hexdigest()


class _Calls:
    def _init_calls(self, max_calls):
        self.max_calls = _integer(max_calls, 1, 10000, "MAX_CALLS")
        self.calls = []

    def _begin(self, phase):
        if len(self.calls) >= self.max_calls:
            raise BackendError("CALL_BUDGET_EXHAUSTED")
        record = {"call_index": len(self.calls), "backend": self.backend,
                  "phase": phase if phase in ("plan", "execute") else "invalid",
                  "model": self.model_id, "success": False, "raw_response": None,
                  "usage": None, "latency_ms": None, "error_code": None}
        self.calls.append(record)
        return record, time.perf_counter()

    @staticmethod
    def _end(record, started):
        record["latency_ms"] = (time.perf_counter() - started) * 1000


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class OpenAIBackend(_Calls):
    """Single-attempt HTTP chat completions with explicit JSON-content output.

    HTTPS is required except literal loopback hosts for local serving/tests.
    TLS verification cannot be disabled. HTTP proxies are disabled to keep the
    destination and credential boundary explicit. API keys are read from one
    named environment variable at call time, never included in recorded input.
    """

    backend = "openai_compatible_http"

    def __init__(self, base_url, model, *, api_key_env=None, timeout_s=60,
                 max_response_bytes=262144, max_new_tokens=512, max_calls=4096,
                 ca_bundle=None):
        if type(model) is not str or not model.strip() or len(model) > 200:
            raise BackendError("INVALID_MODEL")
        if type(base_url) is not str:
            raise BackendError("INVALID_ENDPOINT")
        try:
            url = parse.urlsplit(base_url)
            port = url.port
        except (TypeError, ValueError):
            raise BackendError("INVALID_ENDPOINT") from None
        if (url.scheme not in ("http", "https") or not url.hostname or
                url.username is not None or url.password is not None or url.query or
                url.fragment or any(char.isspace() for char in base_url) or
                (url.scheme == "http" and url.hostname not in ("localhost", "127.0.0.1", "::1")) or
                (port is not None and not 1 <= port <= 65535)):
            raise BackendError("INVALID_ENDPOINT")
        if api_key_env is not None and (type(api_key_env) is not str or
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", api_key_env) is None):
            raise BackendError("INVALID_KEY_ENV")
        if (type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or
                not 0.01 <= timeout_s <= 600):
            raise BackendError("INVALID_TIMEOUT")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model_id = model
        self.api_key_env = api_key_env
        self.timeout_s = float(timeout_s)
        self.max_response_bytes = _integer(max_response_bytes, 64, 1048576, "RESPONSE_LIMIT")
        self.max_new_tokens = _integer(max_new_tokens, 1, 4096, "MAX_NEW_TOKENS")
        context = ssl.create_default_context(cafile=str(ca_bundle) if ca_bundle else None)
        self._opener = request.build_opener(request.ProxyHandler({}), _NoRedirect(),
                                            request.HTTPSHandler(context=context))
        self._init_calls(max_calls)

    def metadata(self):
        return {"backend": self.backend, "model": self.model_id,
                "protocol": "json_content_action", "max_new_tokens": self.max_new_tokens,
                "timeout_s": self.timeout_s, "max_response_bytes": self.max_response_bytes,
                "automatic_retries": 0, "redirects_allowed": False,
                "tls_verification": True, "local_vllm_execution_proven": False}

    def _read(self, response, record, key, deadline):
        chunks = bytearray()
        # read1 avoids waiting for the complete declared body on a drip feed.
        try:
            while len(chunks) <= self.max_response_bytes:
                if time.monotonic() >= deadline:
                    raise BackendError("TIMEOUT")
                remaining = min(65536, self.max_response_bytes + 1 - len(chunks))
                data = response.read1(remaining)
                if not data:
                    break
                chunks.extend(data)
        finally:
            raw = bytes(chunks)
            text = raw.decode("utf-8", errors="replace")
            record["response_sha256"] = hashlib.sha256(raw).hexdigest()
            record["response_bytes_captured"] = len(raw)
            # JSON escaping must not let an echoed credential bypass redaction.
            def contains_secret(value):
                if type(value) is str:
                    return key in value
                if type(value) is list:
                    return any(contains_secret(x) for x in value)
                if type(value) is dict:
                    return any(key in k or contains_secret(v) for k, v in value.items())
                return False
            leaked = bool(key and key in text)
            if key and not leaked:
                try:
                    leaked = contains_secret(json.loads(text))
                except (ValueError, RecursionError):
                    pass
            record["raw_redacted"] = leaked
            record["raw_response"] = "[REDACTED_RESPONSE_CONTAINS_API_KEY]" if leaked else text
        if len(chunks) > self.max_response_bytes:
            raise BackendError("RESPONSE_SIZE_LIMIT")
        if record["raw_redacted"]:
            raise BackendError("CREDENTIAL_ECHO_REJECTED")
        try:
            return bytes(chunks).decode("utf-8", errors="strict")
        except UnicodeError:
            raise BackendError("INVALID_UTF8") from None

    def complete(self, messages, tools, phase):
        record, started = self._begin(phase)
        key = None
        try:
            messages, tools, record["input_sha256"] = _inputs(messages, tools, phase)
            if self.api_key_env:
                key = os.environ.get(self.api_key_env)
                if not key or any(ord(char) < 32 or ord(char) > 126 for char in key):
                    raise BackendError("MISSING_OR_INVALID_API_KEY")
            payload = {"model": self.model_id, "messages": messages, "n": 1,
                       "temperature": 0, "max_tokens": self.max_new_tokens,
                       "stream": False, "response_format": {"type": "json_object"}}
            # Runtime embeds the trusted catalog in messages. Native tools would
            # switch the server/template to a different, step-id-free protocol.
            body = _json_bytes(payload)
            record["request_sha256"] = hashlib.sha256(body).hexdigest()
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if key:
                headers["Authorization"] = "Bearer " + key
            req = request.Request(self.endpoint, data=body, headers=headers, method="POST")
            deadline = time.monotonic() + self.timeout_s
            try:
                response = self._opener.open(req, timeout=self.timeout_s)
            except error.HTTPError as exc:
                with exc:
                    record["http_status"] = exc.code
                    self._read(exc, record, key, deadline)
                raise BackendError("REDIRECT_REJECTED" if 300 <= exc.code < 400 else "HTTP_ERROR") from None
            with response:
                record["http_status"] = response.status
                raw = self._read(response, record, key, deadline)
            if record["http_status"] != 200:
                raise BackendError("HTTP_ERROR")
            envelope = _strict_object(raw)
            if envelope.get("model") != self.model_id:
                raise BackendError("RESPONSE_MODEL_MISMATCH")
            choices = envelope.get("choices")
            if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
                raise BackendError("INVALID_CHOICES")
            usage = envelope.get("usage")
            if usage is not None:
                if type(usage) is not dict or any(type(usage.get(k)) is not int or usage[k] < 0
                        for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
                    raise BackendError("INVALID_USAGE")
                if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                    raise BackendError("INVALID_USAGE")
                record["usage"] = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
            choice = choices[0]
            record["finish_reason"] = choice.get("finish_reason")
            if choice.get("finish_reason") == "length":
                raise BackendError("OUTPUT_TRUNCATED")
            if choice.get("finish_reason") != "stop":
                raise BackendError("INVALID_FINISH_REASON")
            message = choice.get("message")
            if (type(message) is not dict or message.get("role") != "assistant" or
                    message.get("tool_calls") or message.get("function_call") or
                    type(message.get("content")) is not str):
                raise BackendError("CONTENT_PROTOCOL_REQUIRED")
            action = _strict_object(message["content"])
            record["success"] = True
            return action
        except BackendError as exc:
            record["error_code"] = exc.code
            raise
        except (TimeoutError, socket.timeout):
            record["error_code"] = "TIMEOUT"
            raise BackendError("TIMEOUT") from None
        except error.URLError as exc:
            code = "TIMEOUT" if isinstance(exc.reason, (TimeoutError, socket.timeout)) else "TRANSPORT_ERROR"
            record["error_code"] = code
            raise BackendError(code) from None
        except (OSError, ValueError, http.client.HTTPException):
            record["error_code"] = "TRANSPORT_ERROR"
            raise BackendError("TRANSPORT_ERROR") from None
        finally:
            self._end(record, started)


class TransformersBackend(_Calls):
    """Lazy, verified Qwen BF16 CUDA inference; dependency import is offline.

    Greedy decoding is reproducible within the measured environment; it does
    not imply byte-identical GPU outputs across drivers or architectures.
    """

    backend = "transformers_local_cuda"

    def __init__(self, model_dir, manifest_path, *, max_new_tokens=512,
                 max_context_tokens=8192, max_calls=4096, seed=20261206):
        self.model_dir = Path(model_dir)
        self.manifest_path = Path(manifest_path)
        self.model_id = MODEL_ID
        self.max_new_tokens = _integer(max_new_tokens, 1, 4096, "MAX_NEW_TOKENS")
        self.max_context_tokens = _integer(max_context_tokens, 128, 32768, "CONTEXT_LIMIT")
        self.seed = _integer(seed, 0, 2**32 - 1, "SEED")
        self._model = self._tokenizer = self._torch = None
        self._assets = None
        self._runtime = None
        self._init_calls(max_calls)

    def _verify(self):
        from .model_assets import verify_model
        try:
            result = verify_model(self.model_dir, self.manifest_path)
            if (result["model_id"] != MODEL_ID or result["revision"] != REVISION or
                    result["files_sha256"].get("model.safetensors") !=
                    "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"):
                raise ValueError("unexpected model identity")
            return result
        except Exception:
            raise BackendError("MODEL_ASSET_VERIFICATION_FAILED") from None

    def verify_unchanged(self):
        actual = self._verify()
        if self._assets is not None and actual != self._assets:
            raise BackendError("MODEL_ASSETS_CHANGED")
        return actual

    def _load(self):
        if self._model is not None:
            return
        assets = self._verify()
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise BackendError("CUDA_BF16_UNAVAILABLE")
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), use_fast=True,
                                                      local_files_only=True, trust_remote_code=False)
            model, info = AutoModelForCausalLM.from_pretrained(
                str(self.model_dir), local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, attn_implementation="eager",
                output_loading_info=True)
            if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise BackendError("MODEL_LOADING_KEYS_MISMATCH")
            if model.config.model_type != "qwen2" or not tokenizer.is_fast:
                raise BackendError("MODEL_PROFILE_MISMATCH")
            model = model.to("cuda").eval()
            model.requires_grad_(False)
            eos_ids = model.generation_config.eos_token_id
            if not eos_ids:
                raise BackendError("MISSING_EOS_TOKEN")
            self._eos_ids = {eos_ids} if type(eos_ids) is int else set(eos_ids)
            self._generation = GenerationConfig(
                max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1,
                repetition_penalty=1.0, eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                use_cache=True)
            self._assets = assets
            self.verify_unchanged()
            self._torch, self._model, self._tokenizer = torch, model, tokenizer
            self._runtime = {"torch": torch.__version__, "transformers": transformers.__version__,
                             "cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(0),
                             "missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}
        except BackendError:
            raise
        except ImportError:
            raise BackendError("LOCAL_DEPENDENCIES_UNAVAILABLE") from None
        except Exception:
            raise BackendError("LOCAL_MODEL_LOAD_FAILED") from None

    def metadata(self):
        return {"backend": self.backend, "model": MODEL_ID, "revision": REVISION,
                "device": "cuda", "precision": "bfloat16", "attention": "eager",
                "do_sample": False, "num_beams": 1, "repetition_penalty": 1.0,
                "seed": self.seed, "max_new_tokens": self.max_new_tokens,
                "max_context_tokens": self.max_context_tokens, "protocol": "json_content_action",
                "local_files_only": True, "trust_remote_code": False,
                "runtime": self._runtime, "loaded": self._model is not None}

    def complete(self, messages, tools, phase):
        record, started = self._begin(phase)
        try:
            messages, tools, record["input_sha256"] = _inputs(messages, tools, phase)
            self._load()
            tokenizer, torch = self._tokenizer, self._torch
            # The runtime already supplies catalog + JSON-action instructions.
            # Passing tools here injects Qwen's incompatible <tool_call> prompt.
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
            count = encoded["input_ids"].shape[1]
            record["prompt_tokens"] = count
            if count + self.max_new_tokens > min(self.max_context_tokens, self._model.config.max_position_embeddings):
                raise BackendError("CONTEXT_BUDGET_EXCEEDED")
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
            torch.cuda.synchronize()
            inference_start = time.perf_counter()
            with torch.inference_mode():
                output = self._model.generate(**encoded, generation_config=self._generation)
            torch.cuda.synchronize()
            record["generation_latency_ms"] = (time.perf_counter() - inference_start) * 1000
            generated = output[0, count:].tolist()
            stopped = bool(generated and generated[-1] in self._eos_ids)
            content_ids = generated[:-1] if stopped else generated
            # Remove only the terminal generation delimiter; never hide other
            # special tokens to turn an invalid model answer into valid JSON.
            raw = tokenizer.decode(content_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            record["raw_generated_text"] = tokenizer.decode(
                generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            record["terminal_eos_token_id"] = generated[-1] if stopped else None
            record["raw_response"] = raw
            record["response_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            record["usage"] = {"prompt_tokens": count, "completion_tokens": len(generated),
                               "total_tokens": count + len(generated)}
            if not stopped:
                record["finish_reason"] = "length"
                raise BackendError("OUTPUT_TRUNCATED")
            record["finish_reason"] = "stop"
            action = _strict_object(raw)
            record["success"] = True
            return action
        except BackendError as exc:
            record["error_code"] = exc.code
            raise
        except Exception:
            record["error_code"] = "LOCAL_INFERENCE_FAILED"
            raise BackendError("LOCAL_INFERENCE_FAILED") from None
        finally:
            self._end(record, started)
