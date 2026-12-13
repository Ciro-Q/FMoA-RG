"""Qwen chat client used by both source extraction and final reporting."""

import json
import os
import time
import urllib.error
import urllib.request


def add_api_options(parser, timeout):
    parser.add_argument("--model", default=os.getenv("VLM_MODEL", "qwen3.8-flash"))
    parser.add_argument("--base-url", default=os.getenv(
        "VLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    ))
    parser.add_argument("--timeout", type=float, default=timeout)
    parser.add_argument("--retries", type=int, default=2)


def complete(args, content, parse, *, temperature, max_tokens, json_mode=False):
    """Retry transient failures, returning only a complete and validated response."""
    if args.retries < 0 or args.timeout <= 0:
        raise ValueError("Expected nonnegative retries and a positive timeout")
    secret = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("VLM_API_KEY")
    if not secret:
        raise ValueError("Set DASHSCOPE_API_KEY or VLM_API_KEY in the process environment")
    if not args.base_url.startswith("https://"):
        raise ValueError("The Qwen endpoint must use HTTPS")
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": False,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    payload = json.dumps(body).encode("utf-8")
    for attempt in range(args.retries + 1):
        request = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions", data=payload,
            headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                result = json.load(response)
            choice = result["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("Qwen did not finish normally: " + str(choice.get("finish_reason")))
            value = parse(choice["message"]["content"])
            return value, {"model_returned": result.get("model"), "usage": result.get("usage", {}),
                              "request_id": result.get("id")}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace").replace(secret, "[REDACTED]")[:600]
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == args.retries:
                raise RuntimeError("Qwen HTTP " + str(exc.code) + ": " + detail) from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == args.retries:
                raise RuntimeError("Qwen network connection failed; check connectivity to the configured endpoint") from None
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            if attempt == args.retries:
                raise ValueError("Invalid Qwen response after retries: " + str(exc)) from None
        time.sleep(min(2 ** attempt, 8))
