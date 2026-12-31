"""Vision API key pool — round-robin + auto-failover over many API keys.

Shared by the reCAPTCHA and hCaptcha image solvers. Exposes `classify` (yes/no),
`classify_custom`, and `ask` (free-form, e.g. numbered-grid cell picks).

Works against any OpenAI-compatible chat-completions gateway (Mistral pixtral
by default; e.g. Xiaomi MiMo, OpenRouter, a self-hosted vLLM — anything that
takes `messages` with a base64 `image_url` part and answers under
`choices[0].message.content`). Nothing about the gateway is hardcoded:

    VLM_BASE_URL    gateway root, e.g. https://api.mistral.ai/v1 or
                    https://token-plan-sgp.xiaomimimo.com/v1 — /chat/completions
                    is appended unless the URL already names it. Default Mistral.
    VLM_API_KEY     single key from env; VLM_API_KEYS may hold several, comma-
                    or whitespace-separated. When set they override apikey.txt.
                    No keys anywhere + a custom VLM_BASE_URL = a keyless local
                    gateway (llama.cpp/Ollama/vLLM): calls go unauthenticated.
    VLM_MODEL       model for every vision call, overriding the per-solver
                    default (e.g. mimo-v2.6-flash, or a local quantization tag
                    like LFM2.5-VL-3B-...-GGUF:Q4_K_S as llama.cpp names it).

`apikey.txt` (fallback when no env keys) holds thousands of keys; the pool
starts at a caller-chosen offset, rotates round-robin, and on a per-key failure
(401/403/429) parks the key for a wall-clock cooldown and retries the SAME
request on the next key.

Gateways differ in two OpenAI-compat details and the pool adapts to each after
the first call, remembering the shape it learned: strict field sets that reject
`max_tokens` (they want `max_completion_tokens`), and reasoning-first models
that leave `content` empty unless thinking is explicitly disabled.

Sync + stdlib only (urllib) — call from async via asyncio.to_thread.
"""
import itertools
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

# Vision gateway root; the endpoint is derived from it per call (see _endpoint)
# so a .env loaded after this import still takes effect.
_DEFAULT_BASE = "https://api.mistral.ai/v1"
# pixtral-12b-2409 is the vision model that works on the default Mistral gateway.
# mistral-medium-latest returns 429 (rate-limited) for every key in the pool.
# VLM_MODEL (env) overrides this for every pool, whatever a caller passed.
_DEFAULT_MODEL = "pixtral-12b-2409"
# Per-key failures worth rotating past; 5xx is transient (retry same key once).
_ROTATE_STATUS = {401, 403, 429}
_COOLDOWN_S = 60  # wall-clock park duration for a failed key


def _endpoint() -> str:
    """Chat-completions endpoint of the configured vision gateway.

    `VLM_BASE_URL` names the gateway root; a URL that already ends in
    `/chat/completions` is used verbatim. Read per call so the env (or a .env
    loaded later) always wins over anything captured at import time.
    """
    base = os.environ.get("VLM_BASE_URL", _DEFAULT_BASE).rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _env_keys() -> list:
    """Keys from VLM_API_KEYS (comma/whitespace separated) or VLM_API_KEY."""
    raw = os.environ.get("VLM_API_KEYS") or os.environ.get("VLM_API_KEY") or ""
    parts = raw.replace(",", "\n").split()
    return [k for k in parts if k and not k.startswith("#")]


class KeyPool:
    def __init__(self, keyfile: str, model: str = _DEFAULT_MODEL,
                 start_index: int = 0):
        # env keys override the keypool file; the file stays the fallback
        env = _env_keys()
        if env:
            keys = env
        else:
            p = Path(keyfile)
            raw = p.read_text().splitlines() if p.exists() else []
            keys = [k.strip() for k in raw if k.strip() and not k.strip().startswith("#")]
        # dedupe, preserve order
        seen = set()
        self.keys = [k for k in keys if not (k in seen or seen.add(k))]
        # Empty pool allowed at construct time (ONNX-only recaptcha path).
        # classify/ask raise if no keys exist on the default gateway when
        # vision is actually needed; on a custom base URL an empty pool means
        # a keyless local gateway and calls run unauthenticated (self.anon).
        # VLM_MODEL wins over whatever model the caller passed in.
        self.model = os.environ.get("VLM_MODEL") or model
        base = os.environ.get("VLM_BASE_URL", "").rstrip("/")
        self.anon = bool(base) and base != _DEFAULT_BASE and not self.keys
        self._lock = threading.Lock()
        # round-robin cursor, started at a caller-chosen offset to spread load
        if self.keys:
            n = len(self.keys)
            self._cursor = itertools.cycle(
                self.keys[start_index % n:] + self.keys[:start_index % n])
        else:
            self._cursor = itertools.cycle([""])  # dummy; _next_live_key will raise
        self._dead: dict[str, float] = {}   # key -> monotonic time it's live again
        # learned body shape: 1 (default) = max_completion_tokens + thinking
        # explicitly off; 0 = stock OpenAI fallback for gateways that reject
        # that body (see _body). Runs 7/8: thinking-first gateways burn the
        # whole completion cap on chain-of-thought and never reach the
        # Answer: line, so thinking-off is the starting shape, not a retry.
        self._shape = 1
        self._adapts = 0  # shape-flip guard so 400/empty loops can't oscillate
        # one line at construction so a misconfigured or stale gateway config
        # is visible in the container logs without pasting the env file
        log.info("KeyPool: base=%s model=%s keys=%d anon=%s shape=%d",
                 base or _DEFAULT_BASE, self.model, len(self.keys), self.anon,
                 self._shape)

    def _next_live_key(self) -> str:
        with self._lock:
            if not self.keys:
                if self.anon:
                    return ""  # keyless local gateway: no credential to rotate
                raise RuntimeError(
                    "no vision API keys — set VLM_API_KEY/VLM_API_KEYS or fill "
                    "common/apikey.txt (or point VLM_BASE_URL at a keyless "
                    "local gateway) — image challenges need keys "
                    "or classifier=yolo with ONNX model")
            now = time.monotonic()
            for _ in range(len(self.keys)):
                k = next(self._cursor)
                if self._dead.get(k, 0.0) <= now:
                    return k
            # all parked — clear cooldowns and take the next
            self._dead.clear()
            return next(self._cursor)

    def _park(self, key: str, cooldown: float = _COOLDOWN_S):
        with self._lock:
            self._dead[key] = time.monotonic() + cooldown

    def _body(self, image_b64: str, prompt: str, max_tokens: int,
              system: str = "") -> bytes:
        """Request body in the shape this gateway accepts.

        Shape 1 (the default) sends `max_completion_tokens` and turns
        thinking off: every vision task in this solver is a
        format-following job, and thinking-first gateways spend the whole
        completion cap on chain-of-thought and never reach the Answer:
        line. Shape 0 is the stock OpenAI fallback for gateways that 400
        on the shape-1 body. For model names containing "mimo", shape 1
        also carries MiMo's second disable spelling (reasoning_effort
        none, live-verified against api.xiaomimimo.com), because some
        proxies flatten reasoning into content and ignore the thinking
        field entirely.

        `system` (optional) prepends a system message: small models follow an
        output-format contract stated as a system rule far more reliably than
        one buried in a long user prompt.
        """
        cap = "max_completion_tokens" if self._shape else "max_tokens"
        msgs: list = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{image_b64}"}}]})
        body = {
            "model": self.model,
            "messages": msgs,
            cap: max_tokens, "temperature": 0,
        }
        if self._shape:
            body["thinking"] = {"type": "disabled"}
            if "mimo" in (self.model or "").lower():
                body["reasoning_effort"] = "none"
        return json.dumps(body).encode()

    def _call(self, image_b64: str, prompt: str,
              max_keys: int, timeout: int, max_tokens: int,
              system: str = "") -> str:
        """Call the vision gateway, return raw response string (lowercased, stripped).

        Rotates keys on 401/403/429 (parks dead) and 5xx (transient).
        Adapts the request body shape (at most twice per pool, so the
        ladder can't oscillate) when the gateway rejects the current body
        (400) or answers with empty content — those retries do not burn
        key-rotation budget. Returns '' on total failure.
        """
        last_err = None
        tried = 0
        budget = min(max_keys, len(self.keys)) if self.keys else 1
        while tried < budget:
            key = self._next_live_key()
            headers = {"Content-Type": "application/json"}
            if key:  # keyless local gateway sends no Authorization header at all
                headers["Authorization"] = "Bearer " + key
            req = urllib.request.Request(
                _endpoint(), data=self._body(image_b64, prompt, max_tokens, system),
                headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = json.loads(r.read())
                msg = data["choices"][0]["message"]
                # Reasoning-first gateways (MiMo and friends) answer with
                # content=None and stream the trace into reasoning_content —
                # .get or the None.strip() crash below skips straight past
                # the shape adaptation, silently returning '' forever.
                txt = msg.get("content") or ""
                if isinstance(txt, list):  # content-part arrays (OpenAI-style)
                    txt = ' '.join(p.get('text', '') for p in txt if isinstance(p, dict))
                reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
                if isinstance(reason, list):
                    reason = ' '.join(p.get('text', '') for p in reason if isinstance(p, dict))
                if not txt.strip():
                    if self._shape == 0 and self._adapts < 2:
                        # stock body hit a thinking gateway that left content
                        # empty — retry with thinking explicitly off
                        self._adapts += 1
                        log.info("vision gateway returned empty content "
                                 "(reasoning %d chars); retrying with thinking "
                                 "disabled (shape 1)", len(reason))
                        self._shape = 1
                        continue
                    if reason.strip():
                        # thinking still on despite the flag — mine the
                        # Answer: line out of the reasoning trace instead
                        # of throwing the reply away
                        txt = reason
                txt = txt.strip().lower()
                return txt
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}"
                if e.code == 400 and self._adapts < 2:
                    # gateway rejects the current body — walk the shape
                    # ladder the other way: thinking-off shape <-> stock
                    self._adapts += 1
                    log.info("vision gateway rejected shape %d body (HTTP 400); "
                             "adapting to shape %d", self._shape,
                             0 if self._shape else 1)
                    self._shape = 0 if self._shape else 1
                    continue
                if e.code in _ROTATE_STATUS:
                    self._park(key)
                    tried += 1
                    continue
                if 500 <= e.code < 600:
                    tried += 1
                    continue  # transient, try next key
                break  # 4xx we don't understand — stop
            except Exception as e:  # timeout, JSON, network
                last_err = str(e).splitlines()[0]
                tried += 1
                continue
        log.warning("_call failed for %r after key rotation: %s", prompt[:60], last_err)
        return ''

    def _classify_with_prompt(self, image_b64: str, prompt: str,
                               max_keys: int, timeout: int) -> bool:
        return self._call(image_b64, prompt, max_keys, timeout, 8).startswith("y")

    def classify(self, image_b64: str, target: str,
                 max_keys: int = 8, timeout: int = 40) -> bool:
        """Yes/no: does this tile contain `target`? Rotates keys on failure.

        Returns False if every tried key fails (caller treats as 'not a match').
        """
        prompt = (f'Does this image clearly contain a {target} (or a visible part '
                  f'of one)? Answer ONLY "yes" or "no".')
        return self._classify_with_prompt(image_b64, prompt, max_keys, timeout)

    def classify_custom(self, image_b64: str, prompt: str,
                        max_keys: int = 8, timeout: int = 40) -> bool:
        """Yes/no for a custom prompt. Use when the target is a full instruction."""
        return self._classify_with_prompt(image_b64, prompt, max_keys, timeout)

    def ask(self, image_b64: str, prompt: str,
            max_keys: int = 8, timeout: int = 90, max_tokens: int = 512,
            system: str = "") -> str:
        """Ask a free-form question, return the model's full response text.

        Use for numbered-grid challenges (classify → cell number) where
        the answer is a token or short phrase, not just yes/no. The 90 s
        timeout budgets a local GGUF vision model on CPU-ish hardware;
        callers keep their own harder deadlines above it.
        `system` prepends a system message carrying the output-format
        contract — reasoning models leak prose answers without one.
        Returns '' on total failure.
        """
        return self._call(image_b64, prompt, max_keys, timeout, max_tokens,
                          system)


# self-check: pool loads, rotates, and a 1x1 red tile classifies without crashing.
if __name__ == "__main__":
    pool = KeyPool(str(Path(__file__).parent / "apikey.txt"))
    print("keys loaded:", len(pool.keys))
    red = ("iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAYAAACp8Z5+AAAAEUlEQVR42mP8"
           "z8BQz0AEYBxVSFXyW3aBAAAAAElFTkSuQmCC")
    print("classify(red, 'red square') ->", pool.classify(red, "red square"))
