"""Solve the hCaptcha IMAGE challenge with a vision model using numbered-grid classification.

hCaptcha renders images on a <canvas>. Instead of slicing the canvas into tiles and
classifying each tile individually (which fails on reasoning-style challenges like
"click the flower the bee never lands on"), we overlay a numbered grid on the full
canvas and ask the vision model: "which cell number?" This turns an expensive
grounding problem into a simple classification problem — the VLM chooses from N²
labels instead of guessing pixel coordinates, and it costs ONE API call per page
instead of 16.

Grid-overlay also enables drag challenges: ask for two cells (source, target) and
execute a programmatic drag via page.mouse.
"""
import asyncio
import base64
import io
import json
import logging
import os
import random
import re
import time
from pathlib import Path

from PIL import Image, ImageDraw

log = logging.getLogger(__name__)

# Fallback tile grid when gutter detection fails. hCaptcha's classic image
# challenge is 3x3 — a 4x4 label overlay on a 3x3 tile layout splits every
# tile in four and maps clicks onto the wrong pixels. Real tile boundaries
# are detected per canvas in _detect_grid; this is only the floor.
# HC_GRID=<n> pins the count and skips detection (experiment knob).
_GRID = 3
_SKIP_SEL = ".button-submit"
_SKIP_WORDS = ("skip", "跳过", "huppel", "ohita", "überspringen")
_VERIFY_WORDS = ("verify", "verifizieren", "verificar", "vahvista")


# Extracted so the challenge-detection JS is assertable offline. Keep it a NON-RAW
# string: the drag boundary must stay `\\b` (a bare \b is Python backspace 0x08) and the
# '\\n' delimiter must stay literal, else the regex and newline-split silently break.
_CHALLENGE_META_JS = """() => {
        const txt = document.body.innerText;
        const lines = txt.split('\\n').filter(l => l.trim());
        const task = lines.find(l =>
            !l.includes('try again') && !l.match(/^(Skip|Verify|Next|EN)$/) && l.length > 5
        ) || '';
        const c = document.querySelector('canvas');
        const r = c ? c.getBoundingClientRect() : null;
        const hasDrag = /^drag\\b/i.test(task) || /help the (creature|monkey|robot|character)/i.test(task);
        const btn = document.querySelector('.button-submit');
        return {
            target: task,
            canvasRect: r ? {x: r.x, y: r.y, w: c.width, h: c.height, cssW: r.width, cssH: r.height} : null,
            isDrag: hasDrag,
            buttonText: btn ? btn.innerText.trim() : '',
        };
    }"""


async def _challenge_meta(fr) -> dict:
    """Extract challenge task text + detect layout."""
    return await fr.evaluate(_CHALLENGE_META_JS)


async def _get_canvas_b64(fr) -> str:
    """Get the full canvas as a base64-encoded PNG data URL."""
    return await fr.evaluate("""() => {
        const c = document.querySelector('canvas');
        if (!c) return '';
        return c.toDataURL('image/png').split(',')[1];
    }""")


def _img_size(b64: str) -> tuple[int, int]:
    try:
        return Image.open(io.BytesIO(base64.b64decode(b64))).size
    except Exception:
        return (300, 300)


def _grid_overlay(b64: str, geom: dict) -> str:
    """Overlay a numbered grid aligned to *geom* boundaries on a base64 PNG.

    Cell index = row * n + col, labelled in a small yellow box at the cell's
    top-left. Boundaries come from tile detection, so labels sit ON real
    tiles instead of an arbitrary subdivision that cuts tiles in half.
    """
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    xb, yb, n = geom["xb"], geom["yb"], geom["n"]
    w, h = img.size
    draw = ImageDraw.Draw(img)
    for x in xb[1:-1]:
        draw.line([(x, 0), (x, h - 1)], fill="red", width=2)
    for y in yb[1:-1]:
        draw.line([(0, y), (w - 1, y)], fill="red", width=2)
    idx = 0
    for r in range(n):
        for c in range(n):
            tx, ty = xb[c] + 4, yb[r] + 4
            draw.rectangle([tx - 2, ty - 2, tx + 20, ty + 14], fill="yellow")
            draw.text((tx + 2, ty + 1), str(idx), fill="black")
            idx += 1
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


_ROT90 = getattr(Image, "Transpose", Image).ROTATE_90


def _flat_line_positions(img, axis: int) -> list[int]:
    """Pixel columns (axis=0) or rows (axis=1) that are one flat color throughout.

    hCaptcha separates challenge tiles with plain-color gutters, so a line
    flat end to end is a gutter (or a padding edge). Exact per-line spread
    over every pixel (no sampling gaps thin content could hide between).
    Pillow's MIN/MAX extrema filters were removed in 12.x, so this uses a
    pure zip scan — C-level fast on a challenge-sized canvas, and portable
    across Pillow versions. Consecutive flat lines group into runs, reported
    as run centers. `img` must be mode L.
    """
    if axis == 1:
        img = img.transpose(_ROT90)  # rows become columns
    w, h = img.size
    if h < 2:
        return []
    data = img.tobytes()  # mode L: one byte per pixel, row-major
    rows = [data[r * w:(r + 1) * w] for r in range(h)]
    flat = [i for i, col in enumerate(zip(*rows)) if max(col) - min(col) <= 12]
    runs, out = [], []
    for i in flat:
        if runs and i == runs[-1] + 1:
            runs.append(i)
        else:
            if runs:
                out.append(runs[len(runs) // 2])
            runs = [i]
    if runs:
        out.append(runs[len(runs) // 2])
    return out


def _geom_from_n(lines: list[int], size: int, n: int):
    """Cell boundaries for an n-cell axis: a flat line near each internal
    boundary (within 10% of a cell), or None. Rejects accidental flat lines
    (a plain sky across a photo) because they won't land on ALL n-1 slots."""
    inner = [c for c in lines if 2 < c < size - 2]
    tol = 0.10 * size / n
    bounds = []
    for k in range(1, n):
        exp = size * k / n
        cand = [c for c in inner if abs(c - exp) <= tol]
        if not cand:
            return None
        bounds.append(min(cand, key=lambda c: abs(c - exp)))
    if len(set(bounds)) != n - 1:
        return None
    return [0] + bounds + [size]


def _detect_grid(b64: str):
    """Detect the real tile grid from canvas pixels: {n, xb, yb} or None.

    Gutters must line up evenly on BOTH axes with the same tile count before
    we trust a subdivision. HC_GRID pins the candidate (skips the search).
    """
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
    except Exception:
        return None
    w, h = img.size
    if w < 90 or h < 90:
        return None
    pin = os.getenv("HC_GRID", "").strip()
    cands = [int(pin)] if pin.isdigit() else [3, 4, 2, 5]
    for n in cands:
        xb = _geom_from_n(_flat_line_positions(img, 0), w, n)
        yb = _geom_from_n(_flat_line_positions(img, 1), h, n)
        if xb and yb:
            log.info("tile grid detected: %dx%d on %dx%d canvas xb=%s yb=%s",
                     n, n, w, h, xb, yb)
            return {"n": n, "xb": xb, "yb": yb}
    log.info("no tile gutters matched a square grid; fallback %dx%d",
             _GRID, _GRID)
    return None


def _uniform_geom(n: int, w: int, h: int) -> dict:
    """Even subdivision of a w x h canvas — the no-detection fallback."""
    return {"n": n, "xb": [w * k // n for k in range(n + 1)],
            "yb": [h * k // n for k in range(n + 1)]}


_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
}


def _required_count(target: str):
    """Exact cell count demanded by the task text, or None for "all"-style tasks.

    "Select the FOUR shapes that match" -> 4; "Click every grocery item
    requested by the list" -> None. hCaptcha validates exact sets, so
    over-picking fails the round; the cap keeps clicks to the demand.
    Open-ended phrasing ("one or more", "at least") never caps.
    """
    if re.search(r"\b(or more|at least)\b", target.lower()):
        return None
    m = re.search(r"\b(\d{1,2})\b", target)
    if m:
        return int(m.group(1))
    m = re.search(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
        target.lower())
    if m:
        return _COUNT_WORDS[m.group(1)]
    return None


def _parse_cells(text: str, n_cells: int) -> list[int]:
    """Extract the model's cell picks, robust to verbose reasoning prose.

    Reasoning-first models answer in markdown even when told not to:
    enumeration markers ("1. drumstick"), count prefixes ("2x"), and
    mentioned reference cells ("the list shown in cell 11") all leak into a
    naive digit scan. Priority: the explicit `Answer:` line (the prompt's
    contract), else the last line containing nothing but numbers/commas,
    else every in-range number (legacy fallback). Deduplicated, order kept.
    """
    def nums(s):
        out, seen = [], set()
        for m in re.finditer(r"\d+", s):
            v = int(m.group())
            if 0 <= v < n_cells and v not in seen:
                seen.add(v)
                out.append(v)
        return out

    answers = re.findall(r"(?im)^\s*\**\s*answer\s*\**\s*[:=].*$", text)
    if answers:
        return nums(answers[-1])
    for line in reversed([ln for ln in text.splitlines() if ln.strip()]):
        if re.fullmatch(r"[ `\d,]+", line.strip()):
            got = nums(line)
            if got:
                return got
    return nums(text)


def _save_shot(gridded_b64: str, meta: dict) -> None:
    """Persist the gridded challenge image + model exchange for offline audit.

    Best-effort debug tooling: HC_SHOTS_DIR (default /tmp/hc-shots) holds the
    newest ~40 file pairs, served by the server at GET /shots. A .png is the
    EXACT image the model saw; the .json beside it is the exchange (target,
    full response, parsed picks, cap). This answers "is the vision model
    wrong, or was the parse wrong?" without touching the solver box.
    """
    try:
        d = Path(os.getenv("HC_SHOTS_DIR", "/tmp/hc-shots"))
        d.mkdir(parents=True, exist_ok=True)
        stem = "%d" % int(time.time() * 1000)
        (d / (stem + ".png")).write_bytes(base64.b64decode(gridded_b64))
        (d / (stem + ".json")).write_text(json.dumps(meta), encoding="utf-8")
        files = sorted(d.iterdir(), key=lambda p: p.name)
        for old in files[:-40]:
            try:
                old.unlink()
            except OSError:
                pass
    except OSError:
        pass


async def _pick_cells(fr, keypool, target: str) -> tuple[list[int], dict]:
    """Ask the vision model which cells satisfy *target*; returns (picks, geom).

    ONE model call per page. The tile grid is DETECTED from canvas gutters
    (hCaptcha's classic layout is 3x3; a fixed 4x4 subdivision cuts tiles in
    half and mismaps clicks), and the same geometry is returned so clicks use
    the exact cells the model was shown. The system message carries the
    output grammar — small/reasoning models follow a format contract stated
    as a system rule with one worked example far better than "reply ONLY"
    buried in a long user prompt. The parser trusts the final `Answer:` line
    over reasoning prose.
    """
    b64 = await _get_canvas_b64(fr)
    if not b64:
        return [], _uniform_geom(_GRID, 300, 300)
    geom = _detect_grid(b64) or _uniform_geom(_GRID, *_img_size(b64))
    n = geom["n"]
    N = n * n
    gridded = _grid_overlay(b64, geom)
    cap = _required_count(target)
    system = (
        "You are a grid-labeling function. You receive an image with a numbered "
        "grid and a task. Reply with at most one short reasoning line, then a "
        "final line formatted exactly `Answer: 3` or `Answer: 1,4,9` (cell "
        "numbers, comma-separated) or `Answer: none`. Never select the cell "
        "that holds the task text or a reference list — it is the description."
    )
    prompt = (
        f"{n}x{n} grid, cells 0..{N - 1} (yellow label at each cell's "
        f"top-left). Task: \"{target}\". "
    )
    if cap:
        prompt += f"Select EXACTLY {cap} cells. "
    prompt += (
        "Example — task \"Select the 2 images containing a clock\", clocks in "
        f"cells 3 and 9: Answer: 3,9. Which cells satisfy the task?"
    )
    text = await asyncio.to_thread(keypool.ask, gridded, prompt, 8, 40, 200,
                                   system)
    log.info("_pick_cells(%r) -> %s", target, text[:400])
    picks = _parse_cells(text, N)
    if cap and len(picks) > cap:
        log.info("cap %d for %r: %s -> %s", cap, target, picks, picks[:cap])
        picks = picks[:cap]
    _save_shot(gridded, {"target": target, "response": text, "picks": picks,
                         "cap": cap, "geom": geom})
    return picks, geom


async def _classify_tiles(fr, keypool, target: str) -> list[int]:
    """DEPRECATED — use _pick_cells instead."""
    picks, _ = await _pick_cells(fr, keypool, target)
    return picks




async def _click_tiles(page, indices: list[int], geom: dict,
                       cbox: dict, canvas_w: int, canvas_h: int) -> None:
    """Click matching cells on the canvas via page.mouse, using detected geometry.

    page.mouse.click dispatches real OS-level events that hCaptcha respects.
    Canvas pixels scale to the on-screen box by bounding-box/canvas-attribute
    ratio (devicePixelRatio differs between them); cell areas come from the
    same boundaries the overlay drew, so clicks land on the right tiles.
    Each click picks a random point in the cell's middle band rather than
    the exact center — dead-center clicks on every tile are a robot tell
    in mouse-coordinate scoring (pattern borrowed from captain's humanize).
    """
    n = geom["n"]
    sx = cbox["width"] / canvas_w if canvas_w else 1.0
    sy = cbox["height"] / canvas_h if canvas_h else 1.0
    for idx in indices:
        col, row = idx % n, idx // n
        x0, x1 = geom["xb"][col], geom["xb"][col + 1]
        y0, y1 = geom["yb"][row], geom["yb"][row + 1]
        px = x0 + (x1 - x0) * random.uniform(0.32, 0.68)
        py = y0 + (y1 - y0) * random.uniform(0.32, 0.68)
        x, y = cbox["x"] + px * sx, cbox["y"] + py * sy
        try:
            await page.mouse.click(x, y)
            await asyncio.sleep(0.3)
        except Exception as e:
            log.debug("tile %d click: %s", idx, str(e).splitlines()[0])


def _cell_click_xy(geom: dict, idx: int, cbox: dict,
                   canvas_w: int, canvas_h: int) -> tuple[float, float]:
    """On-screen (x, y) center of cell `idx` — same coordinate mapping as
    _click_tiles, but deliberately without jitter: drag drops need the exact
    center so the block lands squarely on the target cell.
    """
    n = geom["n"]
    sx = cbox["width"] / canvas_w if canvas_w else 1.0
    sy = cbox["height"] / canvas_h if canvas_h else 1.0
    col, row = idx % n, idx // n
    px = (geom["xb"][col] + geom["xb"][col + 1]) / 2
    py = (geom["yb"][row] + geom["yb"][row + 1]) / 2
    return (cbox["x"] + px * sx, cbox["y"] + py * sy)


async def _solve_drag(fr, page, keypool) -> bool:
    """Solve a drag challenge: identify source and target cells, then drag.

    Uses the same numbered-grid approach as _pick_cells but asks for TWO
    cells (source=where to grab, target=where to drop). Executes a
    programmatic drag (move, down, animate steps, up) via page.mouse.

    ponytail: best-effort — drag adversarial challenges may still fail.
    Upgrade path: mouse.drag_and_drop or target-specific coordinate tuning.
    """
    b64 = await _get_canvas_b64(fr)
    if not b64:
        return False
    geom = _detect_grid(b64) or _uniform_geom(_GRID, *_img_size(b64))
    n = geom["n"]
    gridded = _grid_overlay(b64, geom)
    prompt = (
        f"This image has a {n}x{n} numbered grid (0..{n * n - 1}, yellow "
        f"label). The task requires dragging one cell to another. "
        f"Reply ONLY two cell numbers: `source,target` — the block to drag, "
        f"then where to drop it (e.g. `4,10`)."
    )
    text = await asyncio.to_thread(keypool.ask, gridded, prompt)
    log.info("_solve_drag -> %s", text[:100])
    nums = re.findall(r"\d+", text)
    if len(nums) < 2:
        log.warning("_solve_drag: couldn't parse source/target from %r", text[:80])
        return False
    src, tgt = int(nums[0]), int(nums[-1])
    cbox = await fr.locator("canvas").bounding_box()
    dims = await fr.evaluate(
        "() => { const c = document.querySelector('canvas');"
        " return c ? [c.width, c.height] : [0, 0]; }")
    if not cbox or not dims or not dims[0]:
        return False
    sx, sy = _cell_click_xy(geom, src, cbox, dims[0], dims[1])
    tx, ty = _cell_click_xy(geom, tgt, cbox, dims[0], dims[1])
    try:
        await page.mouse.move(sx, sy)
        await asyncio.sleep(0.2)
        await page.mouse.down()
        # animate drag in ~10 smooth steps
        steps = 10
        for i in range(1, steps + 1):
            fx = sx + (tx - sx) * i / steps
            fy = sy + (ty - sy) * i / steps
            await page.mouse.move(fx, fy)
            await asyncio.sleep(0.05)
        await page.mouse.up()
        await asyncio.sleep(1)
        log.info("_solve_drag: %d -> %d done", src, tgt)
        return True
    except Exception as e:
        log.warning("_solve_drag failed: %s", str(e).splitlines()[0])
        return False

async def _detect_a11y_text(fr) -> bool:
    """Detect a11y free-text-entry challenge: has text input + canvas."""
    try:
        return await fr.evaluate("""() => {
            const inp = document.querySelector('input[type="text"], textarea, input.text, input.task-text');
            const cv = document.querySelector('canvas');
            return !!(inp && cv);
        }""")
    except Exception:
        return False


async def _solve_a11y_text(fr, page, keypool) -> bool:
    """Solve a11y free-text-entry: OCR distorted text from canvas, type into input."""
    b64 = await _get_canvas_b64(fr)
    if not b64:
        log.warning("a11y: no canvas b64")
        return False
    prompt = (
        "This image contains distorted text characters (CAPTCHA). "
        "Read the text and reply ONLY with the characters shown. "
        "No spaces, no punctuation, just the raw characters."
    )
    text = await asyncio.to_thread(keypool.ask, b64, prompt)
    text = text.strip().replace(" ", "").replace("\n", "")
    log.info("a11y OCR -> %r", text)
    if not text:
        return False
    # type into the text input
    try:
        inp = await fr.query_selector(
            'input[type="text"], textarea, input.text, input.task-text')
        if not inp:
            log.warning("a11y: text input not found")
            return False
        await inp.fill("")
        await inp.type(text, delay=80)
    except Exception as e:
        log.warning("a11y type failed: %s", str(e).splitlines()[0])
        return False
    await asyncio.sleep(0.5)
    clicked, _ = await _click_submit(fr)
    return clicked



async def _click_submit(fr) -> tuple[bool, str]:
    """Click the submit button (Skip/Next/Verify). Returns (clicked, button text).

    The button text is read AT CLICK time: hCaptcha flips Skip->Next once
    tiles are selected, so the caller must judge "was this a skip" from the
    text actually clicked, never a pre-selection snapshot.
    """
    try:
        btn = await fr.query_selector(_SKIP_SEL)
        if btn:
            text = (await btn.inner_text()).strip()
            log.info("submit button: %r", text)
            await btn.click(timeout=5000)
            await asyncio.sleep(2)
            return True, text
    except Exception as e:
        log.warning("submit click: %s", str(e).splitlines()[0])
    return False, ""


async def solve_hcaptcha_challenge(fr, page, keypool, max_pages: int = 5) -> bool:
    """Run the hCaptcha image challenge through all pages to completion.

    Returns True when the challenge was submitted or its frame closed — the
    caller harvests the token to decide whether the submission was accepted.

    Skip semantics (per analyst review of hCaptcha behavior): clicking Skip
    with no selection rerolls the challenge — a new, often easier task — at
    no cost. hCaptcha validates the exact tile set, so an under-picked
    submission scores zero anyway: low-confidence pages are rerolled
    (max 3), not burned. The skip verdict always uses the button text read
    AT CLICK time, never a pre-selection snapshot — Skip flips to Next once
    tiles are selected, and a stale snapshot killed successful page advances.
    """
    meta = await _challenge_meta(fr)
    if not meta.get("canvasRect"):
        log.info("no challenge canvas found")
        return False
    # a11y free-text-entry: text input + distorted image (hCaptcha Enterprise)
    if await _detect_a11y_text(fr):
        log.info("a11y free-text-entry challenge detected")
        return await _solve_a11y_text(fr, page, keypool)
    if meta.get("isDrag"):
        log.warning("drag challenge — best-effort via grid")
        solved = await _solve_drag(fr, page, keypool)
        if not solved:
            await _click_submit(fr)  # Skip if drag fails
        return solved

    target = meta["target"]
    if not target:
        log.info("no challenge target found")
        return False

    log.info("challenge: target=%r btn=%r", target, meta.get("buttonText"))

    rerolls = 0
    for page_num in range(1, max_pages + 1):
        fr = _find_challenge_frame(page)
        if not fr:
            log.info("challenge frame gone — challenge ended")
            return True  # closed early: caller decides via token poll

        meta = await _challenge_meta(fr)
        target = meta.get("target", "")
        btn_text = meta.get("buttonText", "")
        log.info("page %d/%d: target=%r btn=%r", page_num, max_pages,
                 target, btn_text)

        if btn_text.lower() in _VERIFY_WORDS:
            break  # already on the verify page, click it below

        if not target:
            log.info("no target text on this page — Skip to reroll")
            clicked, text = await _click_submit(fr)
            if clicked and text.lower() in _SKIP_WORDS:
                rerolls += 1
                await asyncio.sleep(2)
                continue
            return False

        picks, geom = await _pick_cells(fr, keypool, target)
        log.info("grid pick -> %s (geom n=%d)", picks, geom["n"])
        cap = _required_count(target)
        if (not picks or (cap and len(picks) < cap)) and rerolls < 3:
            # Low confidence: every hCaptcha task has at least one answer,
            # and a short set scores zero — Skip rerolls for free, so take
            # the new challenge instead of submitting a known-bad answer.
            clicked, text = await _click_submit(fr)
            if clicked and text.lower() in _SKIP_WORDS:
                rerolls += 1
                log.info("picked %d/%s — Skip reroll %d/3",
                         len(picks), cap or "?", rerolls)
                await asyncio.sleep(2)
                continue
            # Button was not Skip (selection already armed) — click anyway.

        r = meta["canvasRect"]
        await _click_tiles(page, picks, geom,
                           {"x": r["x"], "y": r["y"],
                            "width": r["cssW"], "height": r["cssH"]},
                           r["w"], r["h"])
        await asyncio.sleep(2)

        clicked, clicked_text = await _click_submit(fr)
        if not clicked:
            return False
        if clicked_text.lower() in _SKIP_WORDS:
            # Still Skip at click time — tile clicks never registered
            # (gutter hits); reroll rather than end the challenge.
            if rerolls >= 3:
                return False
            rerolls += 1
            log.info("tiles unregistered, Skip reroll %d/3", rerolls)
            await asyncio.sleep(2)
            continue
        await asyncio.sleep(2)

    # Last page or verify page: Submit/Verify the whole challenge. If the
    # frame closed on its own the challenge is over — token poll decides.
    fr = _find_challenge_frame(page)
    if not fr:
        return True
    meta = await _challenge_meta(fr)
    log.info("final state: btn=%r", meta.get("buttonText"))
    if meta.get("buttonText", "").lower() not in _SKIP_WORDS:
        await _click_submit(fr)
    return True


def _find_challenge_frame(page):
    """Return the hCaptcha challenge frame, or None."""
    for fr in page.frames:
        u = fr.url or ""
        if "#frame=challenge" in u and "hcaptcha" in u:
            return fr
    return None
