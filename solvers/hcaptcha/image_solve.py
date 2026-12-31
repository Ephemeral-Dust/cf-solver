"""Solve the hCaptcha IMAGE challenge with a vision model using numbered-grid classification.

hCaptcha renders images on a <canvas>. Instead of slicing the canvas into tiles and
classifying each tile individually (which fails on reasoning-style challenges like
"click the flower the bee never lands on"), we overlay a numbered grid on the full
canvas and ask the vision model: "which cell number?" This turns an expensive
grounding problem into a simple classification problem — the VLM chooses from N
labels instead of guessing pixel coordinates, and it costs ONE API call per page
instead of 16. Canvases with no detectable tile grid (free-floating targets)
fall back to point mode: a percentage ruler and coordinate-pair answers.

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

# Uniform n x n grid for the drag solver and the no-canvas edge case. Grid
# challenges get their real, possibly rectangular boundaries from
# _detect_grid; canvases with no consistent grid go to point mode instead.
# HC_GRID=<n> pins a uniform grid and skips detection (experiment knob).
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
    xb, yb = geom["xb"], geom["yb"]
    nx, ny = geom["nx"], geom["ny"]
    w, h = img.size
    draw = ImageDraw.Draw(img)
    for x in xb[1:-1]:
        draw.line([(x, yb[0]), (x, yb[-1] - 1)], fill="red", width=2)
    for y in yb[1:-1]:
        draw.line([(xb[0], y), (xb[-1] - 1, y)], fill="red", width=2)
    idx = 0
    for r in range(ny):
        for c in range(nx):
            tx, ty = xb[c] + 4, yb[r] + 4
            draw.rectangle([tx - 2, ty - 2, tx + 20, ty + 14], fill="yellow")
            draw.text((tx + 2, ty + 1), str(idx), fill="black")
            idx += 1
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


_ROT90 = getattr(Image, "Transpose", Image).ROTATE_90


# A gutter pixel line is one flat color: max-min over the whole line <= tol.
_FLAT_TOL = 12
# A flat line only counts as structure when its constant run spans this
# fraction of the axis it runs along. A 40%-height flat column is a tile
# gutter or a margin edge; a 15% run is just a plain strip of sky in a photo.
_MIN_RUN_FRAC = 0.40
# Flat bands wider than this are margins/UI panels, not tile gutters: their
# boundaries are candidate REGION edges instead of cell boundaries.
_MAX_GUTTER_W = 30
# Gutter centers closer than this describe the SAME cell boundary: a busy
# photo can leave a short flat strip beside the real gutter (content starts
# a few px inside the cell), splitting one boundary into two bands. A false
# band between two real gutters would also break the contiguous-gutter
# assembly in _axis_grids. Clustering keeps the member with the longest run
# — the trustworthy center. Real cell widths are far larger than this.
_GUTTER_MERGE = 16
# A real gutter separates busy content on both sides (probed 0.3 cell in).
# A pixel line whose longest flat run covers this fraction of its length
# reads as background (margin, panel face, header strip), not photo
# content: the clean edge of a reference panel mimics a gutter, tiles with
# real images do not. Tile photos with one flat column (sky) still read
# busy — the run dies at the region edge where the UI background resumes.
_BUSY_RUN_FRAC = 0.75
# Accepted grids: cell size spread (max/min over cells on one axis), cell
# aspect ratio range, region area as a fraction of the canvas.
_MAX_UNIFORMITY = 1.45
_CELL_AR = (0.5, 2.0)
_MIN_REGION_FRAC = 0.25


def _longest_flat_run(line, tol: int) -> tuple[int, int, int]:
    """Longest constant-color run along one pixel line: (length, start, end).

    Tracks an anchor color and restarts when a pixel leaves the tolerance
    window — gutters are solid colors, so a single run spans the gutter.
    """
    best = (1, 0, 0)
    start, anchor = 0, line[0]
    for i in range(1, len(line)):
        if abs(line[i] - anchor) > tol:
            if i - start > best[0]:
                best = (i - start, start, i - 1)
            start, anchor = i, line[i]
    if len(line) - start > best[0]:
        best = (len(line) - start, start, len(line) - 1)
    return best


def _flat_bands(data: bytes, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Vertical structure bands of a mode-L image (row-major bytes).

    Consecutive columns sharing a long vertical constant run group into one
    band: (x_lo, x_hi, run_y0, run_y1). Tile gutters come out narrow; flat
    margins and panel sides come out wide. `img` must be mode L.
    """
    min_run = int(_MIN_RUN_FRAC * h)
    cols = zip(*[data[r * w:(r + 1) * w] for r in range(h)])
    hits = []
    for x, col in enumerate(cols):
        ln, y0, y1 = _longest_flat_run(col, _FLAT_TOL)
        if ln >= min_run:
            hits.append((x, y0, y1))
    bands, cur = [], []
    for x, y0, y1 in hits:
        if (cur and x == cur[-1][0] + 1
                and abs(y0 - cur[-1][1]) <= 12 and abs(y1 - cur[-1][2]) <= 12):
            cur.append((x, y0, y1))
        else:
            if cur:
                bands.append(cur)
            cur = [(x, y0, y1)]
    if cur:
        bands.append(cur)
    out = []
    for band in bands:
        # conservative run shared across the band; union if too disjoint
        y0 = max(seg[1] for seg in band)
        y1 = min(seg[2] for seg in band)
        if y1 - y0 < min_run:
            y0 = min(seg[1] for seg in band)
            y1 = max(seg[2] for seg in band)
        out.append((band[0][0], band[-1][0], y0, y1))
    return out


def _axis_struct(data: bytes, w: int, h: int, flip_runs: bool = False):
    """Split one axis's flat bands into (gutters, region-edge candidates).

    gutters: narrow bands as (center, run_lo, run_hi) — internal cell
    boundaries, plus background bands hugging a canvas edge (they are
    padding, not separators: their center would cut the edge tiles).
    edges: both boundaries of every wide flat band — margins and panel
    sides bound regions rather than cells, so their positions are offered
    to _axis_grids as region closers.
    Adjacent gutters (within _GUTTER_MERGE) are clustered into one boundary,
    keeping the band with the longest flat run.
    flip_runs: when data is a transposed copy of the image, band positions
    are already original-axis rows but the runs run along mirrored columns;
    flip each (run_lo, run_hi) back to original coordinates so both axes'
    runs are comparable in _covers.
    """
    gutters, edges = [], []
    for x_lo, x_hi, y0, y1 in _flat_bands(data, w, h):
        pos = (x_lo + x_hi) // 2
        if x_hi - x_lo + 1 <= _MAX_GUTTER_W:
            if pos <= 12 or pos >= w - 12:
                edges.extend((x_lo, x_hi + 1))
            else:
                gutters.append((pos, y0, y1))
        else:
            edges.extend((x_lo, x_hi + 1))
    gutters.sort()
    merged = []
    for pos, y0, y1 in gutters:
        if merged and pos - merged[-1][0] <= _GUTTER_MERGE:
            if y1 - y0 > merged[-1][2] - merged[-1][1]:
                merged[-1] = (pos, y0, y1)  # longer run = truer boundary
            continue
        merged.append((pos, y0, y1))
    if flip_runs:
        merged = [(p, h - 1 - r1, h - 1 - r0) for p, r0, r1 in merged]
    return merged, sorted(set(e for e in edges if 0 <= e <= w))


def _close_edge(edges: list[int], expected: float, size: int, gap: float):
    """Region boundary closest to the expected cell edge: (pos, real) or None.

    Accepts real flat-band edges within 0.6 cell of the expected position
    (real=True); otherwise clamps the extrapolation itself when it lands
    within 0.6 cell of the canvas bounds (real=False — a grid flush to the
    canvas has no background band there, so the canvas bound IS the edge).
    Callers prefer real closings: a clean UI-panel edge near the expected
    boundary is evidence the region is real, a clamped one is not.
    """
    lo, hi = expected - 0.6 * gap, expected + 0.6 * gap
    cand = [e for e in edges if lo <= e <= hi]
    if cand:
        return (min(cand, key=lambda e: abs(e - expected)), True)
    if -0.6 * gap <= expected <= size + 0.6 * gap:
        return (min(max(expected, 0.0), float(size)), False)
    return None


def _busy_at(data: bytes, size: int, other: int, x: int) -> bool:
    """True if the pixel line at x reads as content, not as a flat UI strip.

    data: mode-L row-major bytes of an image `size` wide by `other` tall
    (pass transposed bytes for the Y axis so original rows read as columns).
    A line whose longest flat run covers >= _BUSY_RUN_FRAC of its length is
    UI background — margin, panel face, header — not photo content.
    """
    if x < 1 or x >= size - 1:
        return False
    col = bytes(data[r * size + x] for r in range(other))
    ln, _, _ = _longest_flat_run(col, _FLAT_TOL)
    return ln < _BUSY_RUN_FRAC * other


def _axis_grids(gutters, edges, size: int,
                data: bytes = b"", other: int = 0) -> list[dict]:
    """Candidate cell-boundary sets for one axis: [{bounds, guts, real}, ...].

    A grid = a contiguous run of >=2 internal gutters lying on one evenly
    spaced grid (cell width = gutter spacing), closed on both sides by
    region boundaries; `real` counts closings made by real flat-band edges
    rather than canvas-bound clamps. Cell sizes must agree within
    _MAX_UNIFORMITY. When pixel `data` (width `size`, height `other`) is
    passed, every gutter must have busy content on both sides — see
    _busy_at. >=2 gutters keeps every candidate at 3+ cells per
    axis — a 2-cell axis is point-mode territory anyway (point mode
    answers any click-select task).
    """
    out = []
    n = len(gutters)
    for i in range(n):
        for j in range(i + 1, n):
            gs = gutters[i:j + 1]
            xs = [g[0] for g in gs]
            gap = (xs[-1] - xs[0]) / (len(xs) - 1)
            if gap < 8:
                continue
            if any(abs(x - (xs[0] + k * gap)) > 0.15 * gap
                   for k, x in enumerate(xs)):
                continue  # gutters must lie on one evenly spaced grid
            if data and other:
                d = max(int(0.3 * gap), _MAX_GUTTER_W // 2 + 4)
                if d < gap // 2 - 1 and any(
                        not _busy_at(data, size, other, x + s * d)
                        for x in xs for s in (-1, 1)):
                    continue  # gutters must divide content, not UI strips
            lo = _close_edge(edges, xs[0] - gap, size, gap)
            hi = _close_edge(edges, xs[-1] + gap, size, gap)
            if lo is None or hi is None or hi[0] - lo[0] < 2 * gap:
                continue
            bounds = [lo[0]] + xs + [hi[0]]
            widths = [bounds[k + 1] - bounds[k] for k in range(len(bounds) - 1)]
            if max(widths) > _MAX_UNIFORMITY * min(widths):
                continue
            if len(bounds) - 1 > 12:
                continue
            out.append({"bounds": bounds, "guts": gs,
                        "real": int(lo[1]) + int(hi[1])})
    return out


def _covers(guts, lo: float, hi: float) -> bool:
    """Every internal gutter's flat run must span region [lo, hi] (15% slop).

    The cross-axis proof that two per-axis grids describe ONE rectangle —
    a vertical gutter flat only beside the header band cannot belong to a
    grid whose rows run through the tiles.
    """
    span = hi - lo
    if span <= 0:
        return False
    slop = 0.15 * span
    return all(g[1] <= lo + slop and g[2] >= hi - slop for g in guts)


def _detect_grid(b64: str):
    """Detect the real challenge grid from canvas pixels: {nx, ny, xb, yb} or None.

    The 2026 widget is a composite UI: a task header band on top, flat
    margins, sometimes a reference panel beside the tiles — gutters are
    flat only WITHIN the challenge region, so whole-canvas line scanning
    cut through tiles (a 5x4 grocery grid read as 3x3, red lines mid-
    sandwich). This finds flat bands per axis, treats narrow bands as
    gutters and wide bands as region edges, assembles cell-boundary
    candidates per axis, and accepts only pairs that cross-validate: every
    chosen gutter's run must span the other axis's region. Rectangular
    grids are first-class; no consistent grid returns None and the caller
    switches to point mode (free-floating targets have no grid at all).
    HC_GRID pins a uniform n x n subdivision and skips detection.
    """
    try:
        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("L")
    except Exception:
        return None
    w, h = img.size
    if w < 90 or h < 90:
        return None
    pin = os.getenv("HC_GRID", "").strip()
    if pin.isdigit():
        n = max(2, int(pin))
        log.info("HC_GRID pins uniform %dx%d grid on %dx%d canvas", n, n, w, h)
        return _uniform_geom(n, w, h)
    ldata = img.tobytes()
    tdata = img.transpose(_ROT90).tobytes()
    gx, ex = _axis_struct(ldata, w, h)
    gy, ey = _axis_struct(tdata, h, w, flip_runs=True)
    if not gx or not gy:
        log.info("no tile gutters on %dx%d canvas (point mode)", w, h)
        return None
    x_cands = _axis_grids(gx, ex, w, ldata, h)
    y_cands = _axis_grids(gy, ey, h, tdata, w)
    best = None
    for xc in x_cands:
        for yc in y_cands:
            x0, x1 = xc["bounds"][0], xc["bounds"][-1]
            y0, y1 = yc["bounds"][0], yc["bounds"][-1]
            if not _covers(xc["guts"], y0, y1) or not _covers(yc["guts"], x0, x1):
                continue
            cw = (x1 - x0) / (len(xc["bounds"]) - 1)
            ch = (y1 - y0) / (len(yc["bounds"]) - 1)
            if not (_CELL_AR[0] <= cw / ch <= _CELL_AR[1]):
                continue
            if (x1 - x0) * (y1 - y0) < _MIN_REGION_FRAC * w * h:
                continue
            score = (x1 - x0) * (y1 - y0)
            if best is None or score > best[0]:
                best = (score, xc["bounds"], yc["bounds"])
    if best:
        xb, yb = best[1], best[2]
        nx, ny = len(xb) - 1, len(yb) - 1
        log.info("challenge grid: %dx%d region [%d,%d]x[%d,%d] on %dx%d canvas",
                 nx, ny, xb[0], xb[-1], yb[0], yb[-1], w, h)
        return {"nx": nx, "ny": ny, "xb": xb, "yb": yb}
    log.info("no cross-validated grid on %dx%d canvas (point mode)", w, h)
    return None


def _uniform_geom(n: int, w: int, h: int) -> dict:
    """Even n x n subdivision of a w x h canvas — the pinned/drag fallback."""
    return {"nx": n, "ny": n,
            "xb": [w * k // n for k in range(n + 1)],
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


# One drag op in percent space: `17,40 -> 71,45` (grab point, arrow, drop
# point; each value 0..100 = percent of image width/height). `->`/`>`/unicode
# arrow all accepted, stray % signs tolerated. The cell-number contract this
# replaces could not address live challenges: the draggable "Move" column
# straddles grid rows, and shadow drop-slots sit at arbitrary points.
_DRAG_PT_RE = re.compile(
    r"(\d{1,3})\s*%?\s*,\s*(\d{1,3})\s*%?\s*(?:->|[>→])\s*"
    r"(\d{1,3})\s*%?\s*,\s*(\d{1,3})\s*%?")


def _parse_drag_pts(text: str) -> list[tuple[int, int, int, int]]:
    """Extract drag operations as (x1%, y1%, x2%, y2%) from the model reply.

    Only the final `Answer:` marker (and whatever trails it) is parsed; a
    reply without one is a parse failure, not a fallback scan. Run 7 proved
    why: a thinking gateway filled the whole completion budget with `x,y`
    prose and never reached an Answer line, and the old whole-reply scan
    mined 13-20 junk ops out of that reasoning soup and dragged them. An
    empty list here means: re-ask, then reroll — never drag prose. Values
    clamp to 0..100; the arrow form is the prompt's contract, and as a
    fallback an Answer tail that is exactly groups of four numbers (no
    arrows) is read as consecutive ops — same leniency _parse_points gives
    point-mode replies.
    """
    mark = None
    for m in re.finditer(r"(?im)^\s*\**\s*answer\s*\**\s*[:=]", text):
        mark = m
    if not mark:
        return []
    tail = text[mark.start():]
    ops = []
    for m in _DRAG_PT_RE.finditer(tail):
        ops.append(tuple(min(int(m.group(i)), 100) for i in range(1, 5)))
    if not ops:
        nums = [min(int(x), 100) for x in re.findall(r"\d{1,3}", tail)]
        if len(nums) >= 4:
            ops = [tuple(nums[i:i + 4]) for i in range(0, len(nums) - 3, 4)]
    return ops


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


async def _pick_cells(fr, keypool, target: str):
    """Ask the vision model which cells satisfy *target*; returns (picks, geom).

    ONE model call per page. When the canvas holds a real tile grid, picks
    are cell indices and geom is that grid (clicks reuse its boundaries).
    When detection finds no grid — free-floating targets on a busy
    background, the area-select family — geom is None and picks are
    (x%, y%) percentage points for _click_points instead. The system
    message carries the output grammar — small/reasoning models follow a
    format contract stated as a system rule with one worked example far
    better than "reply ONLY" buried in a long user prompt. The parser
    trusts the final `Answer:` line over reasoning prose.
    """
    b64 = await _get_canvas_b64(fr)
    if not b64:
        return [], _uniform_geom(_GRID, 300, 300)
    geom = _detect_grid(b64)
    if geom is None:
        return await _pick_points(b64, keypool, target)
    nx, ny = geom["nx"], geom["ny"]
    N = nx * ny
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
        f"{nx}x{ny} grid, cells 0..{N - 1} (yellow label at each cell's "
        f"top-left). Task: \"{target}\". "
    )
    if cap:
        prompt += f"Select EXACTLY {cap} cells. "
    prompt += (
        "Example — task \"Select the 2 images containing a clock\", clocks in "
        f"cells 3 and 9: Answer: 3,9. Which cells satisfy the task?"
    )
    text = await asyncio.to_thread(keypool.ask, gridded, prompt, 8, 180, 1600,
                                   system)
    log.info("_pick_cells(%r) -> %s", target, text[:400])
    picks = _parse_cells(text, N)
    if cap and len(picks) > cap:
        log.info("cap %d for %r: %s -> %s", cap, target, picks, picks[:cap])
        picks = picks[:cap]
    _save_shot(gridded, {"target": target, "response": text, "picks": picks,
                         "cap": cap, "geom": geom})
    return picks, geom


def _ruler_overlay(b64: str) -> str:
    """Overlay a percentage ruler (10x10 red lines, 0..90 labels) on the canvas.

    Point-mode challenges have no tiles to number; the ruler gives the model
    coordinates it can read off the image instead of estimating pixels blind,
    and the same percentages map straight back to canvas pixels on click.
    """
    img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    for k in range(1, 10):
        x, y = w * k // 10, h * k // 10
        draw.line([(x, 0), (x, h - 1)], fill=(255, 60, 60), width=1)
        draw.line([(0, y), (w - 1, y)], fill=(255, 60, 60), width=1)
    for k in range(10):
        draw.text((w * k // 10 + 3, 3), str(k * 10), fill="yellow")
        draw.text((3, h * k // 10 + 3), str(k * 10), fill="yellow")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _parse_points(text: str, cap) -> list[tuple[int, int]]:
    """Extract (x%, y%) pairs from the model reply, Answer: line first.

    Numbers are read in pairs off the final `Answer:` line (the whole reply
    when there is none); values clamp to 0..100, duplicate points drop, and
    the task's exact-count cap trims the list.
    """
    answers = re.findall(r"(?im)^\s*\**\s*answer\s*\**\s*[:=].*$", text)
    src = answers[-1] if answers else text
    nums = [int(m) for m in re.findall(r"\d{1,3}", src)]
    pts, seen = [], set()
    for k in range(0, len(nums) - 1, 2):
        pt = (min(nums[k], 100), min(nums[k + 1], 100))
        if pt not in seen:
            seen.add(pt)
            pts.append(pt)
    if cap and len(pts) > cap:
        pts = pts[:cap]
    return pts


async def _pick_points(b64: str, keypool, target: str):
    """No-grid challenge (area-select family): ask for percentage points.

    Returns (points, None) — the None geom tells the caller to click points
    instead of cells. One point per requested object; the exact-count cap
    trims extras. Points are percents of the image the model was shown.
    """
    cap = _required_count(target)
    marked = _ruler_overlay(b64)
    system = (
        "You are a coordinate-reading function. You receive an image with a "
        "red 10x10 percentage ruler (labels 0,10,...,90 along the top and "
        "left edges) and a task. Reply with at most one short reasoning "
        "line, then a final line formatted exactly `Answer: 34,61 70,15` "
        "(space-separated x,y pairs; each value 0..100 = percent of image "
        "width/height, x first) or `Answer: none`."
    )
    prompt = (
        f"Task: \"{target}\". Give one point at the center of each object "
        f"that satisfies the task. "
    )
    if cap:
        prompt += f"Name EXACTLY {cap} objects. "
    prompt += (
        "Example — task \"Click the two cats\", cats at (34,61) and (70,15): "
        "Answer: 34,61 70,15. Which points satisfy the task?"
    )
    text = await asyncio.to_thread(keypool.ask, marked, prompt, 8, 180, 1600,
                                   system)
    log.info("_pick_points(%r) -> %s", target, text[:400])
    pts = _parse_points(text, cap)
    _save_shot(marked, {"target": target, "response": text, "picks": pts,
                        "cap": cap, "geom": None})
    return pts, None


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
    nx = geom["nx"]
    sx = cbox["width"] / canvas_w if canvas_w else 1.0
    sy = cbox["height"] / canvas_h if canvas_h else 1.0
    for idx in indices:
        col, row = idx % nx, idx // nx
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


def _point_click_xy(fx: float, fy: float, cbox: dict,
                    canvas_w: int, canvas_h: int) -> tuple[float, float]:
    """On-screen (x, y) for an image-percent point — the coordinate mapping
    _click_points uses, without the click (drag drops need it too).
    """
    sx = cbox["width"] / canvas_w if canvas_w else 1.0
    sy = cbox["height"] / canvas_h if canvas_h else 1.0
    px = canvas_w * (fx + random.uniform(-1.5, 1.5)) / 100.0
    py = canvas_h * (fy + random.uniform(-1.5, 1.5)) / 100.0
    return (cbox["x"] + px * sx, cbox["y"] + py * sy)


async def _click_points(page, pts, cbox: dict,
                        canvas_w: int, canvas_h: int) -> None:
    """Click percentage points on the canvas (no-grid point mode).

    Points are percents of the canvas the model was shown (ruler overlay);
    map through the bounding-box/canvas-attribute ratio like _click_tiles.
    A light position jitter keeps taps off the exact ruler-intersection
    coordinates a robot would tap.
    """
    for fx, fy in pts:
        x, y = _point_click_xy(fx, fy, cbox, canvas_w, canvas_h)
        try:
            await page.mouse.click(x, y)
            await asyncio.sleep(0.3)
        except Exception as e:
            log.debug("point (%d,%d) click: %s", fx, fy, str(e).splitlines()[0])


async def _solve_drag(fr, page, keypool, target: str = "") -> bool:
    """Solve a drag challenge: plan drag ops in percent space, execute them.

    Live f95zone challenges ("drag TWO characters to their matching pair")
    broke the old cell-number contract on three counts: the draggable
    "Move" column straddles grid rows so cells cannot address it, drop
    slots are shadow silhouettes at arbitrary points, and executing an
    incomplete plan (1 of 2 drags) parks the widget in "verifying" for
    minutes, burning the solve deadline. So: the point-mode ruler overlay,
    ops as `x1,y1 -> x2,y2` percents (see _parse_drag_pts), the exact drag
    count written into the prompt with randomized example coords (the model
    copies examples verbatim), one corrective re-ask when the plan is
    structurally broken (no Answer line, under-planned, shared drop point,
    or parroted example), and a plan still broken after that rerolls (Skip,
    via the False return) instead of dragging a doomed answer.

    Each op runs through page.mouse (move, down, animate steps, up);
    hCaptcha auto-verifies when every drop lands, and the caller harvests
    the token for the verdict. Saves an audit shot like the other modes:
    this is the path live f95zone challenges take, so the exchange must be
    inspectable. `target` is the challenge task text, recorded for the
    audit shot and sent to the model, which cannot see the widget header
    otherwise.

    ponytail: best-effort — drag adversarial challenges may still fail.
    Upgrade path: mouse.drag_and_drop or target-specific coordinate tuning.
    """
    b64 = await _get_canvas_b64(fr)
    if not b64:
        return False
    cap = _required_count(target)
    marked = _ruler_overlay(b64)
    # Example coords are RANDOMIZED per call: run 5 proved the model copies
    # the example verbatim — a fixed example sat right on real item
    # positions and got echoed back on two different challenges without the
    # model looking at the image at all. Random coords make parroting both
    # detectable (ops == example) and useless (wrong drops fail visibly).
    ex = [(random.randint(10, 45), random.randint(20, 45)),
          (random.randint(55, 90), random.randint(15, 45)),
          (random.randint(10, 45), random.randint(55, 90)),
          (random.randint(55, 90), random.randint(55, 90))]
    ex_single = f"{ex[0][0]},{ex[0][1]} -> {ex[1][0]},{ex[1][1]}"
    ex_multi = f"{ex_single}; {ex[2][0]},{ex[2][1]} -> {ex[3][0]},{ex[3][1]}"
    ex_ops = [(ex[0][0], ex[0][1], ex[1][0], ex[1][1]),
              (ex[2][0], ex[2][1], ex[3][0], ex[3][1])]
    system = (
        "You are a drag planner. You receive an image with a red 10x10 "
        "percentage ruler (labels 0,10,...,90 along the top and left edges) "
        "and a task. Reply with exactly one line and nothing else, "
        f"formatted exactly `Answer: {ex_single}` — grab the "
        "point x1,y1, an arrow, then the drop point x2,y2; each value "
        "0..100 = percent of image width/height, x first. Several drags: "
        f"separate the operations with semicolons, e.g. `Answer: {ex_multi}`. "
        "Only cards carrying a Move handle are draggable — that card column "
        "can be on the LEFT or the RIGHT of the image, find it first; the "
        "photo scene with the shadow slots is on the other side and is "
        "never the drag source. Match each source item to the shadow of "
        "the IDENTICAL animal (same species and colors), not a similar "
        "animal, and never two items on the same spot. The example "
        "coordinates are made up — read the real positions off the ruler."
    )
    task = f'Task: "{target}". ' if target else ""
    need = (f"The task needs EXACTLY {cap} drags — give EXACTLY {cap} "
            f"operations. " if cap else "Give exactly one operation. ")
    example = ex_multi if cap and cap > 1 else ex_single
    prompt = (
        f"{task}Draggable items carry a Move handle; drop targets are "
        f"shadow silhouettes or marked slots. {need}"
        f"Example (made-up coords): Answer: {example}. Plan the drags the "
        f"task asks for, reading real positions off the ruler."
    )
    text = await asyncio.to_thread(keypool.ask, marked, prompt, 8, 180, 1600,
                                   system)
    log.info("_solve_drag -> %s", text[:200])
    ops = _parse_drag_pts(text)
    # one corrective re-ask (same image, one extra model call) when the plan
    # is structurally broken: no Answer line at all, under-planned, two items
    # sharing one drop point, or the reply parroted the example coords
    problems = []
    if not ops:
        problems.append("your reply never produced an Answer line carrying "
                        "the drag operations — answer with the Answer line "
                        "only")
    if cap and 0 < len(ops) < cap:
        problems.append(f"you listed {len(ops)} drag operation(s) but the "
                        f"task needs EXACTLY {cap}")
    if len(ops) >= 2 and len({op[2:] for op in ops}) < len(ops):
        problems.append("two operations drop at the same location — each "
                        "item has its own matching shadow at a different "
                        "location")
    if ops and all(op in ex_ops for op in ops):
        problems.append("you copied the example coordinates instead of "
                        "reading the image")
    if problems:
        fix = ("; ".join(problems).capitalize()
               + ". Re-answer with the correct number of operations, "
                 "semicolon-separated, reading real positions off the ruler, "
                 "as the only line of your reply.")
        text = await asyncio.to_thread(keypool.ask, marked, prompt + "\n" + fix,
                                       8, 180, 1600, system)
        log.info("_solve_drag reask -> %s", text[:200])
        ops = _parse_drag_pts(text)
    if cap and len(ops) > cap:
        log.info("drag cap %d for %r: %s -> %s", cap, target, ops, ops[:cap])
        ops = ops[:cap]
    _save_shot(marked, {"target": target, "response": text,
                        "picks": [list(op) for op in ops],
                        "cap": cap, "geom": None, "mode": "drag"})
    if not ops or (cap and len(ops) < cap):
        log.warning("_solve_drag: plan incomplete (%d/%s ops) in %r",
                    len(ops), cap, text[:80])
        return False
    if len(ops) >= 2 and len({op[2:] for op in ops}) < len(ops):
        log.warning("_solve_drag: duplicate drop points %s — reroll", str(ops))
        return False
    cbox = await fr.locator("canvas").bounding_box()
    dims = await fr.evaluate(
        "() => { const c = document.querySelector('canvas');"
        " return c ? [c.width, c.height] : [0, 0]; }")
    if not cbox or not dims or not dims[0]:
        return False
    for op in ops:
        # percent -> screen mapping shared with point clicks; the light
        # jitter keeps taps off exact ruler intersections but stays well
        # inside a tile (±1.5% of a ~1000px canvas ≈ ±15px).
        sx, sy = _point_click_xy(op[0], op[1], cbox, dims[0], dims[1])
        tx, ty = _point_click_xy(op[2], op[3], cbox, dims[0], dims[1])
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
            await asyncio.sleep(0.6)
            log.info("_solve_drag: %s done", str(op))
        except Exception as e:
            log.warning("_solve_drag op %s failed: %s", op,
                        str(e).splitlines()[0])
            return False
    # hCaptcha auto-verifies once every planned drop has landed; no submit
    # click here — the caller harvests the token to learn the verdict.
    await asyncio.sleep(1)
    return True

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
        log.warning("drag challenge — solving via ruler points")
        solved = await _solve_drag(fr, page, keypool, meta.get("target") or "")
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
        log.info("pick -> %s (%s)", picks,
                 "points" if geom is None
                 else "grid %dx%d" % (geom["nx"], geom["ny"]))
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
        cbox = {"x": r["x"], "y": r["y"],
                "width": r["cssW"], "height": r["cssH"]}
        if geom is None:
            await _click_points(page, picks, cbox, r["w"], r["h"])
        else:
            await _click_tiles(page, picks, geom, cbox, r["w"], r["h"])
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
