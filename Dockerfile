# syntax=docker/dockerfile:1
#
# CF-Solver container image — self-hosted captcha sidecar.
#
#   docker build -t cf-solver .
#   docker run --rm -p 8877:8877 cf-solver
#   curl localhost:8877/health
#
# Notes:
#  * The browser engine is Chromium, so the image carries its runtime libs +
#    Xvfb. Solver processes run under xvfb-run (headless boxes have no display).
#  * CLOAKBROWSER_LICENSE_KEY is read at RUNTIME (env), never baked into a layer.
#    Get a free key: https://cloakbrowser.dev/free
#  * SKIP_BROWSER_DOWNLOAD=1 builds a smaller image for pure-HTTP/PoW types only
#    (cloudflare/turnstile/recaptcha/hcaptcha will fail-fast without it).
#
# Fork patch (2026-12-30):
#  * Added libatomic1 — the Playwright driver node binary fails to load
#    without it ("libatomic.so.1: cannot open shared object file"), which
#    made every browser-based solve return 500.
#  * Added scripts/fetch_models.sh so the ~100 MB ONNX models are baked in;
#    without them reCAPTCHA image challenges degrade to the vision fallback.

FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    # keep the ~760 MB Chromium download out of the repo tree
    CLOAKBROWSER_CACHE_DIR=/opt/cloakbrowser \
    PORT=8877

# ---------------------------------------------------------------------------
# 1. Chromium runtime libs + Xvfb (the browser needs a display server)
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xvfb xauth \
        fonts-liberation fonts-dejavu-core \
        libasound2 libatk1.0-0 libatk-bridge2.0-0 libatspi2.0-0 \
        libatomic1 \
        libcairo2 libcups2 libdbus-1-3 libdrm2 libgbm1 libglib2.0-0 \
        libnspr4 libnss3 libpango-1.0-0 libx11-6 libxcb1 libxcomposite1 \
        libxdamage1 libxext6 libxfixes3 libxi6 libxkbcommon0 libxrandr2 \
        libxrender1 libxshmfence1 libxss1 libxtst6 \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---------------------------------------------------------------------------
# 2. Python deps (lean set — see requirements-docker.txt)
# ---------------------------------------------------------------------------
COPY requirements-docker.txt ./
RUN pip install --no-cache-dir -r requirements-docker.txt

# ---------------------------------------------------------------------------
# 3. App source + ONNX models (baked in so image starts ready)
# ---------------------------------------------------------------------------
COPY . .
RUN bash scripts/fetch_models.sh || echo "WARNING: fetch_models.sh failed — image ships without ONNX models (reCAPTCHA image types degrade)"

# ---------------------------------------------------------------------------
# 4. Browser binary — baked in so the first /solve is fast.
#    SKIP_BROWSER_DOWNLOAD=1 to omit it (pure-HTTP/PoW types still work).
# ---------------------------------------------------------------------------
ARG SKIP_BROWSER_DOWNLOAD=0
# Fault-tolerant: a crash here (e.g. exit 139 SIGSEGV on some hosts) must not
# block the build — cloakbrowser self-heals by downloading at first solve
# (checksum-verified), it just makes that first solve slower.
RUN if [ "$SKIP_BROWSER_DOWNLOAD" != "1" ]; then \
        python -m cloakbrowser install || echo "WARNING: cloakbrowser install failed — browser will download at first /solve"; \
    else \
        echo "browser download skipped (pure-HTTP/PoW types only)"; \
    fi

# ---------------------------------------------------------------------------
# 4b. Node.js — Tencent TDC and other node-dependent flows shell out to 'node'
#     (missing it = "[Errno 2] No such file or directory: 'node'" after all
#     retries). Separate layer ON PURPOSE: installing it here keeps the heavy
#    layers above (pip deps, ONNX models, browser download) cache-hits, so a
#    change to this line does not trigger a full rebuild.
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# 4c. Fonts — the #1 cause of blocks on aggressive sites (cloakbrowser docs):
#    minimal Linux images lack these, so canvas/emoji hashes match no real
#    browser. Tier 1 of the font setup; real Windows fonts are Tier 2.
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        fonts-noto-color-emoji fonts-freefont-ttf fonts-unifont \
        fonts-ipafont-gothic fonts-wqy-zenhei fonts-tlwg-loma-otf \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# 4d. Real Windows fonts (Tier 2) — complete the Windows persona. The 8 font
#     families cloakbrowser checks for (Segoe UI, Segoe UI Light, Calibri,
#     Marlett, MS UI Gothic, Franklin Gothic, Consolas, Courier New) plus
#     bold/italic variants, copied from a real Windows machine. Without them,
#     font enumeration (FingerprintJS/CreepJS) mismatches the Windows claim —
#     a bot tell that can keep managed challenges looping. Once all 8 tells
#     are present the "Incomplete Windows font set" warning stops firing.
# ---------------------------------------------------------------------------
COPY windows-fonts/ /usr/local/share/fonts/windows/
RUN apt-get update && apt-get install -y --no-install-recommends fontconfig \
    && fc-cache -f && rm -rf /var/lib/apt/lists/*

# drop privileges — never run the solver as root
RUN useradd -m -u 10001 solver && chown -R solver:solver /app /opt/cloakbrowser 2>/dev/null || true
USER solver

EXPOSE 8877

# Xvfb-backed start; PORT is honoured by server.py via os.getenv("PORT").
CMD ["xvfb-run", "-a", "-s", "-screen 0 1920x1080x24", "python3", "server.py"]
