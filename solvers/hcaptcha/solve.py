"""Solve hCaptcha locally via CloakBrowser — checkbox, invisible, and real-page.

Three modes:

  1. Checkbox (route-intercept): render .h-captcha widget on an intercepted page,
     auto-click the checkbox inside the cross-origin iframe, harvest the token from
     [name=h-captcha-response]. If a challenge triggers (image grid), solve it via
     Mistral vision (same keypool pattern as the reCAPTCHA solver).

  2. Invisible (execute): hcaptcha.execute() programmatic execution via explicit
     rendering + size=invisible. Zero interaction — works for sitekeys configured
     as invisible / passive.

  3. Real page: navigate the actual site, run pre_actions, solve, optionally
     run post_fetch API calls from the same browser session.
"""
import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path

import cloakbrowser

from solvers.common.mistral import KeyPool
from solvers.common.browser import browser_kwargs, run_pre_actions, run_post_fetch, route_glob

log = logging.getLogger(__name__)
_solve_lock = asyncio.Lock()
_TEMPLATE_PATH = Path(__file__).parent / "template.html"
HTML_TEMPLATE = _TEMPLATE_PATH.read_text()

_KEYFILE = Path(__file__).parent.parent / "common" / "apikey.txt"
_keypool = None


def _get_keypool():
    """Lazy, shared KeyPool for hCaptcha image solving."""
    global _keypool
    if _keypool is None:
        model = os.getenv("HCAPTCHA_MISTRAL_MODEL", "pixtral-12b-2409")
        _keypool = KeyPool(str(_KEYFILE), model=model, start_index=os.getpid())
    return _keypool


# Invisible (execute) page: explicit render + hcaptcha.execute().
# API-compatible with reCAPTCHA — same pattern, different namespace.
_INVISIBLE_PAGE = """<!DOCTYPE html><html><head>
<script src="https://js.hcaptcha.com/1/api.js?onload=onloadHCaptcha&render=explicit" async defer></script>
</head><body>
<script>
  window.__token = ""; window.__err = "";
  function onloadHCaptcha() {
    try {
      var wid = hcaptcha.render('hcaptcha-container', {
        sitekey: '__SITEKEY__',
        size: 'invisible',
        // Newer api.js flows hand the callback an object ({token, key})
        // instead of the bare token string — normalize both shapes here so
        // the harvest never stringifies an object to "[object Object]".
        callback: function(t) {
          window.__token = (t && typeof t === 'object')
            ? String(t.token || t.response || '') : String(t || '');
        },
        'error-callback': function(e) { window.__err = String(e); },
        'expired-callback': function() { window.__err = 'expired'; },
      });
      setTimeout(function() { hcaptcha.execute(wid); }, 300);
    } catch(e) { window.__err = String(e); }
  }
</script>
<div id="hcaptcha-container"></div>
</body></html>"""


def _browser_kwargs(proxy: str = None) -> dict:
    return browser_kwargs("HCAPTCHA", proxy=proxy)


# ── Token harvest ─────────────────────────────────────────────────────

def _looks_like_token(v) -> bool:
    """True if v is plausibly a real hCaptcha token string.

    api.js writes its internal response into the textarea with `dom.value = e`,
    so when the internal flow resolves with an object (the newer async flow
    resolves with {token, key}) the DOM coerces it to the literal string
    "[object Object]" before we ever read it. Reject that and any other
    non-token junk so the caller keeps polling instead of returning garbage
    as a "solved" token.
    """
    return (isinstance(v, str) and len(v) >= 40 and " " not in v
            and not v.startswith(("[object", "{")))


def _token_from_json(obj) -> str:
    """Pull the token string out of a checkcaptcha JSON response.

    Prefers the documented field names; falls back to the longest string
    value anywhere in the payload (tokens are ~100+ chars, everything else
    the API returns is shorter or structured).
    """
    best = ""
    if isinstance(obj, dict):
        for name in ("token", "response", "pass_token", "captcha_token"):
            v = obj.get(name)
            if _looks_like_token(v):
                return v
        for v in obj.values():
            t = _token_from_json(v)
            if len(t) > len(best):
                best = t
    elif isinstance(obj, list):
        for v in obj:
            t = _token_from_json(v)
            if len(t) > len(best):
                best = t
    elif _looks_like_token(obj):
        best = obj
    return best


_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-\.\+/=]{40,}")


def _attach_checkcaptcha_capture(page) -> dict:
    """Start capturing POST checkcaptcha responses into a shared holder.

    The checkcaptcha reply carries the token as plain JSON, immune to the
    api.js textarea-coercion quirk. Fills holder["token"] once the widget's
    own submit lands; holder["diag"] collects what every hcaptcha POST reply
    looked like (endpoint, status, body head), so a solve that yields no
    token still says where it looked and what it found — the server's /logs
    echoes the error string, and that is the only view into a remote solve.
    """
    holder: dict = {}

    async def _on_response(resp):
        url = resp.url or ""
        if holder.get("token") or "hcaptcha" not in url:
            return
        is_check = "checkcaptcha" in url
        if not is_check:
            # Endpoint discovery for the failure diagnostics: the verify
            # endpoint name has moved across api.js generations before, so
            # sample the other hcaptcha POSTs too (capped, head only).
            try:
                method = resp.request.method
            except Exception:
                method = ""
            if method not in ("POST", "PUT") or len(holder.get("diag", [])) >= 8:
                return
        try:
            body = await resp.text()
        except Exception as e:
            if is_check:
                holder.setdefault("diag", []).append(
                    {"u": url[:110], "s": resp.status, "e": str(e)[:100]})
            return
        if not is_check:
            holder.setdefault("diag", []).append(
                {"u": url[:110], "s": resp.status, "h": body[:120]})
            return
        entry = {"u": url[:110], "s": resp.status}
        holder.setdefault("diag", []).append(entry)
        tok = ""
        try:
            tok = _token_from_json(json.loads(body))
            if tok:
                entry["got"] = "json"
        except Exception:
            pass  # body is not plain JSON — fall through to the raw scan
        if not tok:
            cands = _TOKEN_RE.findall(body)
            if cands:
                cand = max(cands, key=len)
                if _looks_like_token(cand):
                    tok = cand
                    entry["got"] = "regex"
        if tok:
            holder["token"] = tok
        else:
            entry["head"] = body[:140]

    page.on("response", _on_response)
    return holder


# Runs in every frame before any page script. Hooks the DOM coercion point
# itself: api.js writes its internal response with `$textArea1.dom.value = e`,
# and newer flows hand it an object ({token, key}) — assigning an object to a
# textarea value stringifies it to "[object Object]" through the prototype
# setter. Wrapping that setter records the raw object BEFORE coercion, so the
# harvest can read the token the DOM was about to destroy. The message
# listener (challenge iframe -> parent) is endpoint-independent backup: only
# JSON-parseable payloads are harvested from it, the rest serves diagnostics.
_HARVEST_INIT_JS = """
(() => {
  const H = (window.__hcHarvest = window.__hcHarvest || {raw: [], msgs: [], err: ''});
  try {
    const d = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value');
    if (d && d.set) {
      Object.defineProperty(HTMLTextAreaElement.prototype, 'value', {
        configurable: true,
        get: d.get,
        set(v) {
          try {
            if (v && typeof v === 'object' && H.raw.length < 20) H.raw.push(JSON.stringify(v));
          } catch (e) { H.err = String(e).slice(0, 120); }
          d.set.call(this, v);
        },
      });
    }
  } catch (e) { H.err = 'setter: ' + String(e).slice(0, 120); }
  window.addEventListener('message', (ev) => {
    try {
      const x = ev.data;
      if (x == null || H.msgs.length >= 60) return;
      const s = typeof x === 'string' ? x : JSON.stringify(x);
      if (s && s.length >= 20 && s.length <= 4000) H.msgs.push(s);
    } catch (e) {}
  }, true);
})()
"""


async def _frame_harvest(page, name: str) -> list:
    """Collect __hcHarvest.<name> entries recorded in every frame of the page."""
    out: list = []
    for fr in page.frames:
        try:
            vals = await fr.evaluate(
                "() => (window.__hcHarvest && window.__hcHarvest.%s) || []" % name)
        except Exception:
            continue
        if vals:
            out.extend(vals)
    return out


def _token_from_recorded(records: list) -> str:
    """Token from raw textarea writes / postMessages recorded pre-coercion.

    Only values that JSON-parse are trusted: a raw substring scan over
    arbitrary payloads could pick an encrypted blob that merely looks
    token-shaped. Newest records first — the final write is the real one.
    """
    for s in reversed(records):
        try:
            obj = json.loads(s) if isinstance(s, str) else s
        except Exception:
            continue
        tok = _token_from_json(obj)
        if tok:
            return tok
    return ""


async def _get_hcaptcha_token(page, max_attempts: int = 30,
                              captured: dict = None) -> str:
    """Poll captured checkcaptcha reply + raw pre-coercion writes + DOM reads.

    `captured` (from _attach_checkcaptcha_capture) is checked first each pass:
    it is the only source immune to api.js coercing an object response into
    the textarea as "[object Object]". The raw-write records from the init
    script hook the same moment from the DOM side, pre-coercion. DOM reads
    are junk-guarded; a value that fails _looks_like_token keeps the poll
    going rather than returning garbage.
    """
    for _ in range(max_attempts):
        if captured and captured.get("token"):
            return captured["token"]
        # data-callback=__hcCb on the stub widget: the callback ARGUMENT is
        # the cleanest capture point api.js offers — the solved response
        # handed over before any textarea round-trip can coerce an object.
        try:
            tok = await page.evaluate("() => window.__hcCbToken || ''")
            if _looks_like_token(tok):
                return tok
        except Exception:
            pass
        # Raw textarea writes captured pre-coercion, newest first: this is
        # the object api.js actually resolved with, read before the DOM
        # stringified it into "[object Object]".
        tok = _token_from_recorded(await _frame_harvest(page, "raw"))
        if tok:
            return tok
        # Check DOM textarea
        try:
            token = await page.evaluate(
                "() => (document.querySelector('[name=h-captcha-response]') || {}).value || ''"
            )
            if _looks_like_token(token):
                return token
        except Exception:
            pass
        # Check via hcaptcha.getResponse() (may hand back an object on new api.js)
        try:
            token = await page.evaluate(
                "() => { try { return hcaptcha.getResponse() || ''; } catch(e) { return ''; } }"
            )
            if isinstance(token, dict):
                token = token.get("token") or token.get("response") or ""
            if _looks_like_token(token):
                return token
        except Exception:
            pass
        await asyncio.sleep(1)
    return ""


async def _click_hcaptcha_checkbox(page, attempts: int = 20) -> bool:
    """Click the checkbox inside the cross-origin hCaptcha iframe."""
    for _ in range(attempts):
        for fr in page.frames:
            if "#frame=checkbox" in (fr.url or ""):
                for sel in ("#checkbox", "div[role=checkbox]", "label", "body"):
                    try:
                        await fr.click(sel, timeout=2000)
                        return True
                    except Exception:
                        continue
        await asyncio.sleep(1)
    return False


def _has_challenge(page) -> bool:
    """Check if a challenge frame with image grid is present."""
    for fr in page.frames:
        u = fr.url or ""
        # hCaptcha uses URL fragment: #frame=challenge&...
        if "#frame=challenge" in u and "hcaptcha" in u:
            return True
    return False


async def _close_challenge(page) -> bool:
    """Dismiss any open challenge by clicking Skip/close."""
    for fr in page.frames:
        u = fr.url or ""
        if "#frame=challenge" in u and "hcaptcha" in u:
            try:
                btn = await fr.query_selector(".button-submit")
                if btn:
                    text = await btn.inner_text()
                    if text.lower() in ("skip", "跳过", "huppel", "ohita", "überspringen"):
                        await btn.click(timeout=3000)
                        await asyncio.sleep(2)
                        return True
                close = await fr.query_selector(".close.button")
                if close:
                    await close.click(timeout=3000)
                    await asyncio.sleep(1)
                    return True
            except Exception:
                pass
    return False


async def _solve_challenge(page) -> bool:
    """Solve the hCaptcha image challenge via Mistral vision."""
    from .image_solve import solve_hcaptcha_challenge
    for fr in page.frames:
        u = fr.url or ""
        if "#frame=challenge" in u and "hcaptcha" in u:
            return await solve_hcaptcha_challenge(fr, page, _get_keypool())
    return False


# ── Main solver: checkbox (route-intercept) ───────────────────────────

async def solve_hcaptcha(sitekey: str, url: str, max_attempts: int = 3,
                         proxy: str = None) -> dict:
    """Solve hCaptcha checkbox via route interception.

    Renders the widget on an intercepted page, auto-clicks the checkbox
    inside the iframe, and harvests the token. If a challenge image grid
    appears, solves it via Mistral vision.

    Returns {token, expires_in, elapsed, method} or {error, elapsed}.
    """
    t0 = time.monotonic()
    async with _solve_lock:
        div = f'<div class="h-captcha" data-sitekey="{sitekey}" data-callback="__hcCb"></div>'
        page_data = HTML_TEMPLATE.replace("<!-- hcaptcha widget -->", div)

        async with await cloakbrowser.launch_async(**_browser_kwargs(proxy)) as browser:
            page = await browser.new_page()
            try:
                await page.route(route_glob(url), lambda r: r.fulfill(body=page_data, status=200))
                await page.add_init_script(_HARVEST_INIT_JS)
                captured = _attach_checkcaptcha_capture(page)
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await asyncio.sleep(3)

                clicked = False
                had_challenge = False
                for attempt in range(1, max_attempts + 1):
                    log.info("hCaptcha attempt %d/%d", attempt, max_attempts)

                    # Try auto-populate (passive/no-challenge config)
                    token = await _get_hcaptcha_token(page, max_attempts=5,
                                                      captured=captured)
                    if token:
                        return {"token": token, "expires_in": 120,
                                "elapsed": round(time.monotonic() - t0, 1),
                                "method": "route-no-click"}

                    # Close any leftover challenge from previous attempt
                    await _close_challenge(page)

                    clicked = await _click_hcaptcha_checkbox(page)
                    log.info("hCaptcha checkbox clicked=%s", clicked)
                    await asyncio.sleep(3)

                    had_challenge = _has_challenge(page)
                    if had_challenge:
                        log.info("hCaptcha challenge detected — solving via vision")
                        solved = await _solve_challenge(page)
                        log.info("hCaptcha challenge solve=%s", solved)
                        if not solved:
                            await _close_challenge(page)

                    token = await _get_hcaptcha_token(page, max_attempts=15,
                                                      captured=captured)
                    if token:
                        return {"token": token, "expires_in": 120,
                                "elapsed": round(time.monotonic() - t0, 1),
                                "method": "route"}

                    await asyncio.sleep(3 * attempt)  # backoff

                # The failure must be self-describing: on a remote instance
                # the error string in the solve record is the only view into
                # what the browser saw.
                try:
                    cb = await page.evaluate(
                        "() => String(window.__hcCbToken || '')")
                except Exception:
                    cb = ""
                diag = {
                    "clicked": clicked,
                    "challenge": had_challenge,
                    "cb": cb[:120],
                    "check": captured.get("diag", [])[-6:],
                    "raw": [str(v)[:160] for v in
                            (await _frame_harvest(page, "raw"))[-6:]],
                    "msgs": [str(v)[:160] for v in
                             (await _frame_harvest(page, "msgs"))[-4:]],
                }
                return {"error": "No token obtained: "
                                 + json.dumps(diag, default=str)[:700],
                        "elapsed": round(time.monotonic() - t0, 1)}
            finally:
                await page.close()


# ── Invisible (execute) ────────────────────────────────────────────────

async def solve_hcaptcha_invisible(sitekey: str, url: str, proxy: str = None) -> dict:
    """Solve hCaptcha invisible via programmatic hcaptcha.execute().

    Zero interaction — the token arrives without any challenge. Works for
    sitekeys configured as invisible/passive.

    Returns {token, elapsed, method} or {error, elapsed}.
    """
    t0 = time.monotonic()
    body = _INVISIBLE_PAGE.replace("__SITEKEY__", sitekey)
    async with _solve_lock:
        async with await cloakbrowser.launch_async(**_browser_kwargs(proxy)) as browser:
            page = await browser.new_page()
            try:
                await page.route(route_glob(url), lambda r: r.fulfill(body=body, status=200))
                await page.add_init_script(_HARVEST_INIT_JS)
                captured = _attach_checkcaptcha_capture(page)
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                for _ in range(25):
                    await asyncio.sleep(1)
                    if captured.get("token"):
                        return {"token": captured["token"],
                                "elapsed": round(time.monotonic() - t0, 1),
                                "method": "invisible"}
                    token = _token_from_recorded(await _frame_harvest(page, "raw"))
                    if token:
                        return {"token": token,
                                "elapsed": round(time.monotonic() - t0, 1),
                                "method": "invisible"}
                    token = await page.evaluate("() => window.__token || ''")
                    if _looks_like_token(token):
                        return {"token": token,
                                "elapsed": round(time.monotonic() - t0, 1),
                                "method": "invisible"}
                    err = await page.evaluate("() => window.__err || ''")
                    if err:
                        return {"error": f"execute() failed: {err}",
                                "elapsed": round(time.monotonic() - t0, 1)}
                diag = {"check": captured.get("diag", [])[-4:],
                        "raw": [str(v)[:160] for v in
                                (await _frame_harvest(page, "raw"))[-4:]]}
                return {"error": "execute() timed out: "
                                 + json.dumps(diag, default=str)[:500],
                        "elapsed": round(time.monotonic() - t0, 1)}
            finally:
                await page.close()


# ── Real page solver ──────────────────────────────────────────────────

# Sitekey passed as evaluate() arg `k` (injection-safe). The api.js append is guarded
# (script[src*='js.hcaptcha.com']) so it's added only when absent.
_WIDGET_INJECT_JS = (
    "([k, rq]) => {"
    "  const d = document.createElement('div');"
    "  d.className = 'h-captcha';"
    "  d.setAttribute('data-sitekey', k);"
    "  if (rq) d.setAttribute('data-rqdata', rq);"
    "  document.body.prepend(d);"
    "  if (!document.querySelector(\"script[src*='js.hcaptcha.com']\")) {"
    "    const s = document.createElement('script');"
    "    s.src = 'https://js.hcaptcha.com/1/api.js';"
    "    s.async = true; s.defer = true;"
    "    document.head.appendChild(s);"
    "  }"
    "}"
)


async def _inject_hcaptcha_widget(page, sitekey: str, rqdata: str = "") -> None:
    """Inject a .h-captcha widget (+ api.js if absent), sitekey + optional rqdata."""
    await page.evaluate(_WIDGET_INJECT_JS, [sitekey, rqdata or ""])


async def solve_hcaptcha_realpage(url: str, sitekey: str = None,
                                   timeout_s: int = 60,
                                   pre_actions: list = None,
                                   post_fetch: list = None,
                                   rqdata: str = None,
                                   proxy: str = None) -> dict:
    """Navigate a real page, execute pre_actions, click hCaptcha checkbox,
    return token + cookies + optional post_fetch results.

    rqdata — hCaptcha Enterprise extra data (set via data-rqdata on widget).
    pre_actions — steps before hCaptcha appears:
      [{"type": "click", "selector": "text=Continue"},
       {"type": "fill", "selector": "input[type=email]", "value": "user@example.com"}]

    post_fetch — API calls from same browser (__TOKEN__ placeholder):
      [{"url": "https://api.example.com/verify", "body": {"token": "__TOKEN__"}}]

    Use __TOKEN__ placeholder in post_fetch bodies to inject the solved token.
    """
    """Navigate a real page, execute pre_actions, click hCaptcha checkbox,
    return token + cookies + optional post_fetch results.

    pre_actions — steps before hCaptcha appears:
      [{"type": "click", "selector": "text=Continue"},
       {"type": "fill", "selector": "input[type=email]", "value": "user@example.com"}]

    post_fetch — API calls from same browser (__TOKEN__ placeholder):
      [{"url": "https://api.example.com/verify", "body": {"token": "__TOKEN__"}}]

    Use __TOKEN__ placeholder in post_fetch bodies to inject the solved token.
    """
    t0 = time.monotonic()
    async with _solve_lock:
        async with await cloakbrowser.launch_async(**_browser_kwargs(proxy)) as browser:
            page = await browser.new_page()
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=45000)
                if pre_actions:
                    await run_pre_actions(page, pre_actions)
                    await asyncio.sleep(2)

                # Inject our own widget if the page doesn't have one.
                # No data-theme — a hard-coded theme is a fixed real-page fingerprint.
                if sitekey:
                    await _inject_hcaptcha_widget(page, sitekey, rqdata or "")
                    await asyncio.sleep(3)

                clicked = await _click_hcaptcha_checkbox(page)
                log.info("Real-page checkbox clicked=%s", clicked)
                await asyncio.sleep(2)

                if _has_challenge(page):
                    log.info("Real-page: solving image challenge")
                    await _solve_challenge(page)

                # Harvest token
                token = ""
                deadline = time.monotonic() + timeout_s
                while time.monotonic() < deadline:
                    try:
                        token = await page.evaluate(
                            "() => (document.querySelector('[name=h-captcha-response]') || {}).value || ''"
                        )
                        if token:
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(1)

                cookies = await page.context.cookies()
                result = {"token": token, "verify_success": bool(token),
                          "cookies": cookies, "method": "real-page",
                          "elapsed": round(time.monotonic() - t0, 1)}

                # Post-fetch from the same session (parameterized — injection-safe).
                if post_fetch and token:
                    result["post_fetch"] = await run_post_fetch(page, post_fetch, token)

                return result
            finally:
                await page.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "checkbox"
    sk = sys.argv[2] if len(sys.argv) > 2 else "345e6d03-eb0c-4911-a63c-05a819bfdc09"
    if mode == "invisible":
        res = asyncio.run(solve_hcaptcha_invisible(sk, "https://7y7j.github.io/"))
    elif mode == "realpage":
        res = asyncio.run(solve_hcaptcha_realpage("https://7y7j.github.io/", sk))
    else:
        res = asyncio.run(solve_hcaptcha(sk, "https://7y7j.github.io/"))
    print(res)
