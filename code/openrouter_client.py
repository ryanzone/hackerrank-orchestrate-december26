"""
OpenRouter runtime client for the HackerRank Orchestrate campaign agent.

Python 3.9+; standard library only.
Environment:
    OPENROUTER_API_KEY=sk-or-v1-...
Optional:
    OPENROUTER_PRIMARY_MODEL=meta/muse-ember-1.1:free
    OPENROUTER_VISION_MODEL=nvidia/nemotron-3.5-super-vl:free
    OPENROUTER_FALLBACK_MODEL=recursive/flint-v1.1:free

This module provides:
- OpenAI-compatible Chat Completions requests through OpenRouter
- model fallback on transport/provider failures
- optional tool calling (the application executes returned tools)
- optional image input
- token/cost usage collection (reported usage; free-model cost is normally $0)
- JSON-object response mode when supported by the selected provider/model

It does NOT execute tools, calculate campaign metrics, or enforce campaign constraints.
Keep those responsibilities in your Python agent and independent evaluator.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence
import random
import threading
from pathlib import Path

try:  # optional: .env support when python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

API_URL = "https://openrouter.ai/api/v1/chat/completions"
# process-wide cap on in-flight requests (free-tier rate limits); override with OPENROUTER_MAX_CONCURRENCY
_SEM = threading.Semaphore(int(os.getenv("OPENROUTER_MAX_CONCURRENCY", "6")))

PRIMARY_MODEL = os.getenv(
    "OPENROUTER_PRIMARY_MODEL", "meta/muse-ember-1.1:free"
)
VISION_MODEL = os.getenv(
    "OPENROUTER_VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free"
)
FALLBACK_MODEL = os.getenv(
    "OPENROUTER_FALLBACK_MODEL", "recursive/flint-v1.1:free"
)


class OpenRouterError(RuntimeError):
    """Raised when all configured OpenRouter model attempts fail."""


class QuotaExhausted(OpenRouterError):
    """Daily free-model request quota is used up: retrying or switching free models cannot help."""


_QUOTA_HIT = threading.Event()  # process-wide: once the daily quota is gone every later call fails instantly


class OpenRouterClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        app_name: str = "Orchestrate Campaign Agent",
        site_url: str = "https://www.hackerrank.com/",
        timeout: int = 90,
        max_retries: int = 4,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing. Set it as an environment variable."
            )
        self.timeout = timeout
        self.max_retries = max_retries
        self.app_name = app_name
        self.site_url = site_url
        self.usage: List[Dict[str, Any]] = []
        self.errors: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if _QUOTA_HIT.is_set():
            raise QuotaExhausted("free-models-per-day quota exhausted earlier in this run")
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            API_URL,
            data=body,
            method="POST",
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "HTTP-Referer": self.site_url,
                "X-Title": self.app_name,
            },
        )
        try:
            with _SEM, urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 429 and "free-models-per-day" in detail:
                _QUOTA_HIT.set()
                raise QuotaExhausted("HTTP 429 from OpenRouter: free-models-per-day quota exhausted") from exc
            raise OpenRouterError(
                "HTTP {} from OpenRouter: {}".format(exc.code, detail[:1200])
            ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise OpenRouterError("OpenRouter request failed: {}".format(exc)) from exc

    @staticmethod
    def _message_content(response: Dict[str, Any]) -> Any:
        choices = response.get("choices") or []
        if not choices:
            raise OpenRouterError("Provider returned no choices: {}".format(response))
        message = choices[0].get("message") or {}
        return message

    def chat(
        self,
        messages: Sequence[Dict[str, Any]],
        *,
        model: Optional[str] = None,
        vision: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        json_mode: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        reasoning_effort: Optional[str] = None,
        fallback: bool = True,
    ) -> Dict[str, Any]:
        """
        Return the full OpenRouter response. If tools are supplied, inspect
        response["choices"][0]["message"]["tool_calls"] and execute them in
        your own application before sending tool results in a follow-up call.
        """
        first = model or (VISION_MODEL if vision else PRIMARY_MODEL)
        models = [first]
        if fallback:
            for candidate in (FALLBACK_MODEL, VISION_MODEL if not vision else PRIMARY_MODEL):
                if candidate not in models:
                    models.append(candidate)

        last_error: Optional[Exception] = None
        for selected_model in models:
            payload: Dict[str, Any] = {
                "model": selected_model,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice or "auto"
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            if reasoning_effort:
                payload["reasoning"] = {"effort": reasoning_effort}

            for attempt in range(self.max_retries + 1):
                started = time.time()
                try:
                    response = self._post(payload)
                    elapsed = round(time.time() - started, 3)
                    message = self._message_content(response)
                    usage = response.get("usage") or {}
                    with self._lock:
                      self.usage.append({
                        "model": response.get("model", selected_model),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "total_tokens": usage.get("total_tokens"),
                        "cost": usage.get("cost"),
                        "latency_seconds": elapsed,
                        "fallback_used": selected_model != first,
                        "finish_reason": ((response.get("choices") or [{}])[0] or {}).get("finish_reason"),
                        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                      })
                    return response
                except QuotaExhausted as exc:
                    with self._lock:
                        self.errors.append({"model": selected_model, "error": str(exc)[:200], "quota": True})
                    raise
                except OpenRouterError as exc:
                    last_error = exc
                    with self._lock:
                        self.errors.append({"model": selected_model, "error": str(exc)[:200]})
                    # Retry transient failures; do not retry obvious request errors.
                    message = str(exc).lower()
                    permanent = any(x in message for x in (
                        "http 400", "http 401", "http 403", "http 404", "http 422"
                    ))
                    if permanent or attempt >= self.max_retries:
                        break
                    time.sleep(min(2 ** (attempt + 1) + random.random(), 30))  # exponential backoff + jitter (429/5xx/timeouts)

        raise OpenRouterError(
            "All OpenRouter model attempts failed. Last error: {}".format(last_error)
        )

    def text(
        self,
        system: str,
        user: str,
        **kwargs: Any
    ) -> str:
        response = self.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            **kwargs
        )
        message = self._message_content(response)
        return message.get("content") or ""

    def inspect_image(
        self,
        prompt: str,
        image_path: str,
        *,
        detail: str = "high",
        **kwargs: Any
    ) -> str:
        """Send one local image as a data URL to a vision-capable model."""
        extension = os.path.splitext(image_path)[1].lower()
        mime = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(extension)
        if not mime:
            raise ValueError("Image must be JPG, JPEG, PNG, or WEBP.")
        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("ascii")
        data_url = "data:{};base64,{}".format(mime, encoded)
        response = self.chat(
            [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": data_url, "detail": detail
                    }},
                ],
            }],
            vision=True,
            **kwargs
        )
        message = self._message_content(response)
        return message.get("content") or ""

    def usage_report(self) -> Dict[str, Any]:
        total_prompt = sum(x.get("prompt_tokens") or 0 for x in self.usage)
        total_completion = sum(x.get("completion_tokens") or 0 for x in self.usage)
        total_tokens = sum(x.get("total_tokens") or 0 for x in self.usage)
        return {
            "provider": "OpenRouter",
            "calls": len(self.usage),
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "average_tokens_per_call": (
                round(total_tokens / len(self.usage), 2) if self.usage else 0
            ),
            "reported_cost_usd": sum(
                float(x.get("cost") or 0) for x in self.usage
            ),
            "models": self.usage,
        }


def quota_status(api_key: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Free-model daily request quota from GET /api/v1/key (does not consume quota). None if unreachable."""
    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8")).get("data") or {}
        return {"is_free_tier": d.get("is_free_tier"), **(d.get("free_model_daily_requests") or {})}
    except Exception:
        return None


def _smoke_test() -> None:
    client = OpenRouterClient()
    answer = client.text(
        system=(
            "You are a concise assistant. Answer accurately. "
            "Do not invent facts."
        ),
        user="Reply with exactly: OPENROUTER_OK",
        max_tokens=100,
        temperature=0,
    )
    print("Model response:", answer)
    print("Usage:", json.dumps(client.usage_report(), indent=2))


if __name__ == "__main__":
    _smoke_test()
