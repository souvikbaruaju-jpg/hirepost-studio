import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import traceback
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from urllib.parse import urlencode, urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

# ==============================================================================
# CONFIGURATION (Set in Render / Cloud Environment Variables)
# ==============================================================================
LINKEDIN_CLIENT_ID = os.getenv("LINKEDIN_CLIENT_ID", "").strip()
LINKEDIN_CLIENT_SECRET = os.getenv("LINKEDIN_CLIENT_SECRET", "").strip()
# Sanitize accidental brackets, quotes, or trailing slashes in APP_BASE_URL
APP_BASE_URL = os.getenv("APP_BASE_URL", "").strip().strip("[]()\"' ").rstrip("/")
SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip() or secrets.token_hex(32)
LINKEDIN_VERSION = os.getenv("LINKEDIN_VERSION", "202611").strip()
DEFAULT_STUDIO = os.getenv("DEFAULT_STUDIO", "hiring").strip().lower()

# --- Multi-Provider Free AI Keys ---
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip().strip("\"'")
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").strip().strip("\"'")
GROQ_API_KEYS = [k.strip().strip("\"'") for k in os.getenv("GROQ_API_KEY", "").split(",") if k.strip()]
MISTRAL_API_KEYS = [k.strip().strip("\"'") for k in os.getenv("MISTRAL_API_KEY", "").split(",") if k.strip()]
OPENROUTER_API_KEYS = [k.strip().strip("\"'") for k in os.getenv("OPENROUTER_API_KEY", "").split(",") if k.strip()]
GEMINI_API_KEYS = [k.strip().strip("\"'") for k in os.getenv("GEMINI_API_KEY", "").split(",") if k.strip()]

# --- Quotas, Caching & Security ---
USER_DAILY_LIMIT = int(os.getenv("USER_DAILY_LIMIT", "45"))
GUEST_DAILY_LIMIT = int(os.getenv("GUEST_DAILY_LIMIT", "3"))
IP_HOURLY_BURST = int(os.getenv("IP_HOURLY_BURST", "120"))
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(12 * 1024 * 1024)))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "86400"))
CACHE_MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
MAX_JD_CHARS = 9000
WATERFALL_TIME_BUDGET = 38.0  # Always finish cleanly before Render's proxy timeout

# Verified active 2026 model pools (fast & JSON-reliable first!)
# Note: Cloudflare GPT-OSS models require /v1/responses, so /v1/chat/completions uses these models:
CLOUDFLARE_MODELS = [
    "@cf/meta/llama-4-scout-17b-16e-instruct",
    "@cf/google/gemma-4-26b-a4b-it",
    "@cf/qwen/qwen3.8-27b",
    "@cf/mistralai/mistral-small-3.1-24b-instruct",
    "@cf/meta/llama-3.1-8b-instruct",
]
CLOUDFLARE_VISION_MODEL = "@cf/meta/llama-4-scout-17b-16e-instruct"

GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]

MISTRAL_MODELS = [
    "mistral-small-latest",
]

OPENROUTER_MODELS = [
    "openrouter/free",
]

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
]

SESSION_COOKIE = "hirepost_li_session"
STATE_COOKIE = "hirepost_li_state"

# ==============================================================================
# IN-MEMORY STATE: ASYNC CLIENT, COOLDOWNS, DIAGNOSTICS, CACHE, RATE LIMITS
# ==============================================================================
http_client: httpx.AsyncClient | None = None
_cooldowns: dict[str, float] = {}
_last_provider_errors: dict[str, str] = {}
_jd_cache: OrderedDict[str, tuple[float, dict]] = OrderedDict()
_user_hits: dict[str, list[float]] = defaultdict(list)
_guest_hits: dict[str, list[float]] = defaultdict(list)
_ip_burst_hits: dict[str, list[float]] = defaultdict(list)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=6.0, read=18.0, write=15.0, pool=6.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=25),
        http2=False,
    )
    yield
    await http_client.aclose()


app = FastAPI(title="HirePost & BrandPulse Suite v3.0 — AI Hiring & Employer Branding Cloud", lifespan=lifespan)

allowed_origins = [APP_BASE_URL] if APP_BASE_URL else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True if APP_BASE_URL else False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-User-Gemini-Key"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": f"Server error ({type(exc).__name__}): {str(exc)[:180]}"},
    )


@app.middleware("http")
async def security_and_size_middleware(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_BODY_BYTES:
        return JSONResponse(
            status_code=413,
            content={"detail": "Upload too large. Please keep uploads (JDs, images, or PDF carousels) under 12 MB."},
        )

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


# ==============================================================================
# PURE-STDLIB AUTHENTICATED SESSION ENCRYPTION (Encrypt-then-MAC, Zero DB)
# ==============================================================================
def _derive_keys():
    master = SESSION_SECRET.encode("utf-8")
    enc_key = hashlib.sha256(b"hirepost-enc:" + master).digest()
    mac_key = hashlib.sha256(b"hirepost-mac:" + master).digest()
    return enc_key, mac_key


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hmac.new(enc_key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def seal_session(payload: dict) -> str:
    enc_key, mac_key = _derive_keys()
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    nonce = secrets.token_bytes(16)
    stream = _keystream(enc_key, nonce, len(raw))
    ciphertext = bytes(a ^ b for a, b in zip(raw, stream))
    tag = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(nonce + tag + ciphertext).decode("ascii")


def open_session(token: str):
    if not token:
        return None
    try:
        enc_key, mac_key = _derive_keys()
        blob = base64.urlsafe_b64decode(token.encode("ascii"))
        if len(blob) < 48:
            return None
        nonce, tag, ciphertext = blob[:16], blob[16:48], blob[48:]
        expected = hmac.new(mac_key, nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            return None
        stream = _keystream(enc_key, nonce, len(ciphertext))
        raw = bytes(a ^ b for a, b in zip(ciphertext, stream))
        data = json.loads(raw.decode("utf-8"))
        if data.get("exp") and time.time() > float(data["exp"]):
            return None
        return data
    except Exception:
        return None


def get_base_url(request: Request) -> str:
    if APP_BASE_URL:
        return APP_BASE_URL
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme or "http"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}".rstrip("/")


def is_https_request(request: Request) -> bool:
    return get_base_url(request).startswith("https://")


def verify_same_origin(request: Request):
    origin = request.headers.get("origin") or request.headers.get("referer")
    if not origin:
        return
    expected_host = urlparse(get_base_url(request)).netloc.lower()
    req_host = urlparse(origin).netloc.lower()
    if expected_host and req_host and req_host != expected_host:
        raise HTTPException(status_code=403, detail="Cross-origin request blocked by CSRF policy.")


def get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ==============================================================================
# COOLDOWN, DIAGNOSTICS & CACHE HELPERS
# ==============================================================================
def is_in_cooldown(key: str) -> bool:
    until = _cooldowns.get(key, 0.0)
    if until > time.time():
        return True
    if key in _cooldowns:
        _cooldowns.pop(key, None)
    return False


def mark_cooldown(key: str, seconds: int):
    _cooldowns[key] = time.time() + max(30, seconds)


def record_provider_error(key: str, status: int, detail: str):
    short = re.sub(r"\s+", " ", (detail or "")).strip()[:160]
    _last_provider_errors[key] = f"HTTP {status}: {short}" if short else f"HTTP {status}"
    print(f"[AI FAIL] {key} -> {_last_provider_errors[key]}")


def clear_provider_error(key: str):
    _last_provider_errors.pop(key, None)


def parse_retry_after(resp: httpx.Response, default_sec: int = 300) -> int:
    ra = resp.headers.get("retry-after", "").strip()
    if ra.isdigit():
        return min(max(int(ra), 60), 1800)
    return default_sec


def cache_get(cache_key: str):
    item = _jd_cache.get(cache_key)
    if not item:
        return None
    ts, val = item
    if time.time() - ts > CACHE_TTL_SECONDS:
        _jd_cache.pop(cache_key, None)
        return None
    _jd_cache.move_to_end(cache_key)
    return val


def cache_set(cache_key: str, val: dict):
    _jd_cache[cache_key] = (time.time(), val)
    _jd_cache.move_to_end(cache_key)
    while len(_jd_cache) > CACHE_MAX_ENTRIES:
        _jd_cache.popitem(last=False)


def active_providers_summary() -> dict:
    return {
        "cloudflare": bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN),
        "groq": len(GROQ_API_KEYS),
        "mistral": len(MISTRAL_API_KEYS),
        "openrouter": len(OPENROUTER_API_KEYS),
        "gemini": len(GEMINI_API_KEYS),
    }


def has_any_ai_provider() -> bool:
    s = active_providers_summary()
    return bool(s["cloudflare"] or s["groq"] or s["mistral"] or s["openrouter"] or s["gemini"])


# ==============================================================================
# LINKEDIN FORMATTING & HELPER UTILITIES
# ==============================================================================
def li_headers(access_token: str, content_type: str = "application/json") -> dict:
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Linkedin-Version": LINKEDIN_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
    }
    if content_type:
        headers["Content-Type"] = content_type
    return headers


def to_unicode_bold(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 65 <= code <= 90:
            out.append(chr(0x1D5D4 + (code - 65)))
        elif 97 <= code <= 122:
            out.append(chr(0x1D5EE + (code - 97)))
        elif 48 <= code <= 57:
            out.append(chr(0x1D7EC + (code - 48)))
        else:
            out.append(ch)
    return "".join(out)


def apply_markdown_bold(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", lambda m: to_unicode_bold(m.group(1)), text)


def build_hashtags(raw_tags, company_name: str = "", job_title: str = "", department: str = "") -> str:
    company_slug = "".join(w.capitalize() for w in re.findall(r"[A-Za-z0-9]+", company_name or "")[:3])
    base = []
    if company_slug:
        base.append(f"#{company_slug}")
    base.append("#Hiring")

    extras = []
    seen = {t.lower() for t in base}
    candidates = []

    if isinstance(raw_tags, list):
        candidates.extend(raw_tags)
    elif isinstance(raw_tags, str):
        candidates.extend(re.findall(r"#?[A-Za-z0-9]+", raw_tags))

    for phrase in [job_title, department, "CareerOpportunity", "NowHiring"]:
        words = re.findall(r"[A-Za-z0-9]+", phrase or "")
        if words:
            candidates.append("".join(w.capitalize() for w in words[:3]))

    for tag in candidates:
        clean = re.sub(r"[^A-Za-z0-9]", "", str(tag).lstrip("#"))
        if not clean or len(clean) < 2:
            continue
        formatted = "#" + clean[0].upper() + clean[1:]
        if formatted.lower() not in seen:
            seen.add(formatted.lower())
            extras.append(formatted)
        if len(base) + len(extras) >= 6:
            break

    return " ".join(base + extras)


def format_caption(
    raw_caption: str,
    caption_style: str = "executive",
    company_name: str = "",
    job_title: str = "",
    department: str = "",
    recruiter_email: str = "",
) -> str:
    text = (raw_caption or "").replace("\r\n", "\n").strip()
    if not text:
        return ""

    text = apply_markdown_bold(text)
    if caption_style != "executive":
        return text

    found_tags = re.findall(r"#[A-Za-z0-9_]+", text)
    body_lines = []
    for ln in text.split("\n"):
        s = ln.strip()
        if s == ".":
            continue
        if s and all(tok.startswith("#") for tok in s.split()):
            continue
        body_lines.append(ln)

    body = "\n".join(body_lines).strip()
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", body) if p.strip()]
    if not paras:
        return text

    paras[0] = to_unicode_bold(paras[0])

    if len(paras) >= 2 and job_title:
        jt = job_title.strip()
        bold_jt = to_unicode_bold(jt)
        if bold_jt not in paras[1]:
            paras[1] = re.sub(re.escape(jt), bold_jt, paras[1], count=1, flags=re.IGNORECASE)

    if recruiter_email and recruiter_email.lower() not in "\n".join(paras).lower():
        paras.append(
            f"If you are ready to create measurable impact, please share your profile directly with me at {recruiter_email}."
        )

    hashtag_line = build_hashtags(found_tags, company_name, job_title, department)
    dot_spacers = ".\n.\n.\n.\n."
    return "\n\n".join(paras) + "\n" + dot_spacers + "\n" + hashtag_line


def prepare_linkedin_commentary(caption: str, company_name: str = "", company_org_id: str = "") -> str:
    text = apply_markdown_bold((caption or "").replace("\r\n", "\n").strip())

    placeholder = "ZZZCOMPANYMENTIONTOKENZZZ"
    has_mention = False
    clean_org_id = re.sub(r"\D", "", company_org_id or "")
    clean_company = (company_name or "").strip()

    if clean_org_id and clean_company and clean_company in text:
        text = text.replace(clean_company, placeholder, 1)
        has_mention = True

    reserved_re = re.compile(r"([\\|{}@\[\]()<>*_~])")
    text = reserved_re.sub(r"\\\1", text)
    text = re.sub(r"#(?![A-Za-z0-9])", r"\\#", text)

    if has_mention:
        escaped_name = reserved_re.sub(r"\\\1", clean_company)
        mention = f"@[{escaped_name}](urn:li:organization:{clean_org_id})"
        text = text.replace(placeholder, mention, 1)

    return text


def extract_base64_image(obj) -> str:
    if isinstance(obj, str):
        s = obj.strip()
        if s.startswith("data:image/"):
            return s
        if len(s) > 200 and (s.startswith("iVBORw0KGgo") or s.startswith("/9j/")):
            return s
        return ""
    if isinstance(obj, dict):
        for k in (
            "posterBase64", "posterDataUrl", "posterImageBase64", "imageBase64",
            "dataUrl", "base64", "image", "poster", "media",
        ):
            if k in obj:
                found = extract_base64_image(obj[k])
                if found:
                    return found
        for v in obj.values():
            found = extract_base64_image(v)
            if found:
                return found
    if isinstance(obj, list):
        for item in obj:
            found = extract_base64_image(item)
            if found:
                return found
    return ""


def decode_image_bytes(raw_img: str):
    content_type = "image/png"
    s = raw_img.strip()
    if s.startswith("data:"):
        header, _, s = s.partition(",")
        m = re.search(r"data:([^;]+)", header)
        if m:
            content_type = m.group(1)
    s = re.sub(r"\s+", "", s)
    missing_padding = len(s) % 4
    if missing_padding:
        s += "=" * (4 - missing_padding)
    return base64.b64decode(s), content_type


def build_style_instruction(caption_style: str, company_name: str, recruiter_email: str) -> str:
    comp = company_name.strip() or "our organization"
    cta = (
        f"please share your profile directly with me at {recruiter_email.strip()}."
        if recruiter_email.strip()
        else "please send me a direct message or comment below to connect."
    )
    if caption_style == "structured":
        return f"""
STRICT LINKEDIN CAPTION FORMAT (STRUCTURED SCANNABLE):
- Line 1: A bold hook wrapped in **double asterisks** about the role's impact at {comp}.
- Short 2-line intro naming the **Job Title** wrapped in **double asterisks** and {comp}.
- Compact scannable section with 3-4 crisp single-line highlights using simple "•" bullets.
- Clear CTA line: "{cta}"
- Final line: 5-6 CamelCase hashtags relevant to {comp}, the role, and location.
"""
    if caption_style == "conversational":
        return f"""
STRICT LINKEDIN CAPTION FORMAT (WARM CONVERSATIONAL LEADER):
- Warm, authentic first-person hiring note (3 short paragraphs, no buzzword clichés).
- Bold the opening hook sentence and the **Job Title** using **double asterisks**.
- Mention {comp} naturally in paragraph 2 and why someone ambitious will love this team.
- Close cleanly with: "{cta}"
- Final line: 5-6 clean CamelCase hashtags.
"""
    return f"""
STRICT LINKEDIN CAPTION FORMAT (EXECUTIVE 4-PARAGRAPH PROSE):
Write clean executive prose — NO bullet points, NO emojis, NO section headers.

Paragraph 1: One punchy, authoritative sentence (12-18 words) sharing a leadership thought on why this function drives operational excellence. Wrap the ENTIRE first sentence in **double asterisks**.

Paragraph 2: Start with "At {comp}, we are looking for..." and wrap the exact Job Title in **double asterisks**, followed by the key strengths needed and core business impact.

Paragraph 3: Start with "In this role, you will..." and summarize 3-4 core responsibilities and key tools/systems in one crisp, fluid sentence.

Paragraph 4: Start with "If you have [experience range] of proven [domain] expertise ([qualifications]) and are ready to create measurable impact, {cta}"

Final line: Exactly 6 CamelCase hashtags on one line starting with the company name hashtag and #Hiring followed by 4 specific role/domain hashtags.
"""


def _extract_json_block(raw_text: str) -> str:
    s = (raw_text or "").strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE).strip()
    if s.startswith("{") and s.endswith("}"):
        return s
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    return m.group(0) if m else s


def _postprocess_model_output(
    raw_text: str,
    want_json: bool,
    caption_style: str,
    company_name: str,
    recruiter_email: str,
    meta: dict,
) -> str | None:
    if not raw_text:
        return None
    if want_json:
        try:
            cleaned = _extract_json_block(raw_text)
            obj = json.loads(cleaned)
            if not isinstance(obj, dict):
                return None
            jt = obj.get("jobTitle") or ""
            dept = obj.get("department") or ""
            if isinstance(obj.get("caption"), str) and obj["caption"].strip():
                obj["caption"] = format_caption(
                    obj["caption"], caption_style, company_name, jt, dept, recruiter_email
                )
            return json.dumps(obj, ensure_ascii=False)
        except Exception:
            return None
    cleaned_prose = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    return format_caption(
        cleaned_prose,
        caption_style,
        company_name,
        meta.get("jobTitle", ""),
        meta.get("department", ""),
        recruiter_email,
    )


# ==============================================================================
# ASYNC MULTI-PROVIDER AI WATERFALL CALLERS
# ==============================================================================
async def _call_openai_compat(
    provider_name: str,
    endpoint_url: str,
    api_key: str,
    model: str,
    system_text: str,
    user_text: str,
    want_json: bool,
    extra_headers: dict | None = None,
    inline_image: tuple[str, str] | None = None,
) -> tuple[str | None, int]:
    cd_key = f"{provider_name}:{model}"
    if is_in_cooldown(cd_key):
        return None, 429

    if inline_image:
        mime, b64 = inline_image
        user_content = [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    else:
        user_content = user_text

    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.35 if want_json else 0.6,
    }

    # Provider-specific token & reasoning optimization so reasoning models NEVER truncate JSON
    if provider_name == "groq":
        payload["max_completion_tokens"] = 2200
        if "qwen" in model.lower():
            payload["reasoning_effort"] = "none"
        elif "gpt-oss" in model.lower():
            payload["reasoning_effort"] = "low"
        if want_json:
            payload["response_format"] = {"type": "json_object"}
    elif provider_name == "mistral":
        payload["max_tokens"] = 1800
        if want_json:
            payload["response_format"] = {"type": "json_object"}
    elif provider_name == "cloudflare":
        payload["max_tokens"] = 2200
        # Omit response_format on Cloudflare to avoid 400 errors on models lacking strict json_object mode;
        # prompt + _extract_json_block guarantees clean JSON extraction.
    else:
        payload["max_tokens"] = 1800

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    try:
        res = await http_client.post(endpoint_url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        record_provider_error(cd_key, 504, str(exc))
        mark_cooldown(cd_key, 60)
        return None, 504

    # If a provider rejected response_format or reasoning_effort with HTTP 400, retry once cleanly without them
    if res.status_code == 400 and ("response_format" in payload or "reasoning_effort" in payload):
        retry_payload = {k: v for k, v in payload.items() if k not in ("response_format", "reasoning_effort")}
        try:
            res = await http_client.post(endpoint_url, headers=headers, json=retry_payload)
        except httpx.HTTPError as exc:
            record_provider_error(cd_key, 504, str(exc))
            mark_cooldown(cd_key, 60)
            return None, 504

    if res.status_code == 200:
        try:
            data = res.json()
        except Exception:
            record_provider_error(cd_key, 502, "Non-JSON response body")
            return None, 502
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
            if content.strip():
                clear_provider_error(cd_key)
                return content, 200
        record_provider_error(cd_key, 502, "Empty completion content")
        return None, 502

    record_provider_error(cd_key, res.status_code, res.text)
    if res.status_code == 429:
        mark_cooldown(cd_key, parse_retry_after(res, 300))
    elif res.status_code in (404, 410):
        mark_cooldown(cd_key, 21600)
    elif res.status_code in (401, 403):
        mark_cooldown(cd_key, 1800)
    elif res.status_code >= 500:
        mark_cooldown(cd_key, 90)
    return None, res.status_code


async def _call_gemini(
    api_key: str,
    model: str,
    body: dict,
    key_index: int = 0,
    is_user_key: bool = False,
) -> tuple[str | None, int]:
    cd_key = f"gemini:{key_index}:{model}"
    if not is_user_key and is_in_cooldown(cd_key):
        return None, 429

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        res = await http_client.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=body,
        )
    except httpx.HTTPError as exc:
        if not is_user_key:
            record_provider_error(cd_key, 504, str(exc))
            mark_cooldown(cd_key, 60)
        return None, 504

    if res.status_code == 200:
        try:
            data = res.json()
            text = data["candidates"][0]["content"]["parts"][0].get("text", "")
            if text.strip():
                clear_provider_error(cd_key)
                return text, 200
        except Exception:
            record_provider_error(cd_key, 502, "Malformed Gemini JSON")
            return None, 502

    if not is_user_key:
        record_provider_error(cd_key, res.status_code, res.text)
        if res.status_code == 429:
            mark_cooldown(cd_key, parse_retry_after(res, 900))
        elif res.status_code in (404, 410):
            mark_cooldown(cd_key, 21600)
        elif res.status_code >= 500:
            mark_cooldown(cd_key, 90)
    return None, res.status_code


# ==============================================================================
# ROUTES: FRONTEND & HEALTH
# ==============================================================================
@app.get("/health")
def health():
    now = time.time()
    active_cds = {k: int(v - now) for k, v in _cooldowns.items() if v > now}
    return {
        "status": "ok",
        "version": "3.0-suite",
        "default_studio": DEFAULT_STUDIO,
        "employer_brand_enabled": True,
        "app_base_url": APP_BASE_URL or "(auto)",
        "oauth_configured": bool(LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET),
        "ai_configured": has_any_ai_provider(),
        "providers": active_providers_summary(),
        "cache_entries": len(_jd_cache),
        "active_cooldowns": active_cds,
        "last_provider_errors": _last_provider_errors,
        "limits": {
            "signed_in_daily": USER_DAILY_LIMIT,
            "guest_daily": GUEST_DAILY_LIMIT,
        },
    }


def _read_html_file(filename: str):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/")
def serve_frontend():
    if DEFAULT_STUDIO == "brand":
        eb = _read_html_file("employer_brand.html")
        if eb is not None:
            return HTMLResponse(content=eb)
    hiring = _read_html_file("index.html")
    if hiring is not None:
        return HTMLResponse(content=hiring)
    eb = _read_html_file("employer_brand.html")
    if eb is not None:
        return HTMLResponse(content=eb)
    return HTMLResponse("<h2>Frontend HTML not found in deployment directory.</h2>", status_code=500)


@app.get("/hiring")
def serve_hiring_studio():
    hiring = _read_html_file("index.html")
    if hiring is None:
        return RedirectResponse(url="/", status_code=302)
    return HTMLResponse(content=hiring)


@app.get("/brand")
def serve_employer_brand_studio():
    eb = _read_html_file("employer_brand.html")
    if eb is None:
        return HTMLResponse("<h2>employer_brand.html not found in deployment directory.</h2>", status_code=500)
    return HTMLResponse(content=eb)


# ==============================================================================
# ROUTES: MULTI-USER LINKEDIN OAUTH 2.0 (3-LEGGED)
# ==============================================================================
@app.get("/auth/linkedin")
def linkedin_login(request: Request, next: str = ""):
    if not LINKEDIN_CLIENT_ID or not LINKEDIN_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="LinkedIn OAuth is not configured on the server.")

    state = secrets.token_urlsafe(24)
    redirect_uri = f"{get_base_url(request)}/auth/linkedin/callback"
    params = {
        "response_type": "code",
        "client_id": LINKEDIN_CLIENT_ID,
        "redirect_uri": redirect_uri,
        "state": state,
        "scope": "openid profile email w_member_social",
    }
    auth_url = f"https://www.linkedin.com/oauth/v2/authorization?{urlencode(params)}"
    resp = RedirectResponse(url=auth_url, status_code=302)
    safe_next = "/brand" if next == "/brand" else "/"
    resp.set_cookie(
        key=STATE_COOKIE,
        value=f"{state}|{safe_next}",
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        max_age=600,
    )
    return resp


@app.get("/auth/linkedin/callback")
async def linkedin_callback(
    request: Request,
    code: str = "",
    state: str = "",
    error: str = "",
    error_description: str = "",
):
    if error:
        return RedirectResponse(url=f"/?auth_error={urlencode({'m': error_description or error})[2:]}", status_code=302)

    raw_state_cookie = request.cookies.get(STATE_COOKIE, "")
    expected_state, _, next_path = raw_state_cookie.partition("|")
    if next_path not in ("/", "/brand"):
        next_path = "/"
    if not state or not expected_state or not hmac.compare_digest(state, expected_state):
        return RedirectResponse(url=f"{next_path}?auth_error=Invalid+OAuth+state.+Please+try+signing+in+again.", status_code=302)

    redirect_uri = f"{get_base_url(request)}/auth/linkedin/callback"
    token_res = await http_client.post(
        "https://www.linkedin.com/oauth/v2/accessToken",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": LINKEDIN_CLIENT_ID,
            "client_secret": LINKEDIN_CLIENT_SECRET,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    if not token_res.is_success:
        return RedirectResponse(url="/?auth_error=LinkedIn+token+exchange+failed.+Check+redirect+URL.", status_code=302)

    token_data = token_res.json()
    access_token = token_data.get("access_token", "")
    expires_in = int(token_data.get("expires_in", 5184000))

    profile_res = await http_client.get(
        "https://api.linkedin.com/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    if not profile_res.is_success:
        return RedirectResponse(url="/?auth_error=Could+not+load+LinkedIn+profile.", status_code=302)

    profile = profile_res.json()
    sub = profile.get("sub", "")
    if not sub:
        return RedirectResponse(url="/?auth_error=LinkedIn+profile+ID+missing.", status_code=302)

    session_data = {
        "access_token": access_token,
        "author_urn": f"urn:li:person:{sub}",
        "name": profile.get("name", "LinkedIn Member"),
        "email": profile.get("email", ""),
        "picture": profile.get("picture", ""),
        "exp": int(time.time()) + min(expires_in, 5184000),
    }

    resp = RedirectResponse(url=f"{next_path}?linkedin=connected", status_code=302)
    resp.delete_cookie(STATE_COOKIE)
    resp.set_cookie(
        key=SESSION_COOKIE,
        value=seal_session(session_data),
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        max_age=min(expires_in, 5184000),
    )
    return resp


@app.get("/auth/me")
def auth_me(request: Request):
    oauth_ready = bool(LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET)
    sess = open_session(request.cookies.get(SESSION_COOKIE, ""))
    now = time.time()
    if not sess:
        ip = get_client_ip(request)
        used = len([t for t in _guest_hits.get(ip, []) if now - t < 86400])
        return {
            "authenticated": False,
            "oauth_configured": oauth_ready,
            "ai_configured": has_any_ai_provider(),
            "has_hiring_studio": os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")) and DEFAULT_STUDIO != "brand",
            "ai_quota": {"used": used, "limit": GUEST_DAILY_LIMIT, "tier": "guest"},
        }
    urn = sess.get("author_urn", "")
    used = len([t for t in _user_hits.get(urn, []) if now - t < 86400])
    return {
        "authenticated": True,
        "oauth_configured": oauth_ready,
        "ai_configured": has_any_ai_provider(),
        "name": sess.get("name", ""),
        "email": sess.get("email", ""),
        "picture": sess.get("picture", ""),
        "author_urn": urn,
        "has_hiring_studio": os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")) and DEFAULT_STUDIO != "brand",
        "ai_quota": {"used": used, "limit": USER_DAILY_LIMIT, "tier": "member"},
    }


@app.post("/auth/logout")
def auth_logout(request: Request, response: Response):
    verify_same_origin(request)
    response.delete_cookie(SESSION_COOKIE)
    return {"status": "logged_out"}


# ==============================================================================
# ROUTE: HIGH-SCALE ASYNC AI WATERFALL PROXY
# ==============================================================================
@app.post("/ai-proxy")
async def ai_proxy(request: Request):
    started = time.time()
    body = await request.json()
    user_gemini_key = (request.headers.get("x-user-gemini-key") or "").strip()

    if not user_gemini_key and not has_any_ai_provider():
        raise HTTPException(
            status_code=503,
            detail="No AI providers configured on server. Add Cloudflare, Groq, Mistral, or Gemini keys in Render.",
        )

    sess = open_session(request.cookies.get(SESSION_COOKIE, ""))
    client_ip = get_client_ip(request)
    now = time.time()

    if not user_gemini_key:
        _ip_burst_hits[client_ip] = [t for t in _ip_burst_hits[client_ip] if now - t < 3600]
        if len(_ip_burst_hits[client_ip]) >= IP_HOURLY_BURST:
            raise HTTPException(status_code=429, detail="Network burst limit reached. Please try again in a few minutes.")

        if sess and sess.get("author_urn"):
            urn = sess["author_urn"]
            _user_hits[urn] = [t for t in _user_hits[urn] if now - t < 86400]
            if len(_user_hits[urn]) >= USER_DAILY_LIMIT:
                raise HTTPException(
                    status_code=429,
                    detail=f"You have reached your {USER_DAILY_LIMIT} daily AI extractions. Add your own free key in Brand Studio for unlimited runs.",
                )
        else:
            _guest_hits[client_ip] = [t for t in _guest_hits[client_ip] if now - t < 86400]
            if len(_guest_hits[client_ip]) >= GUEST_DAILY_LIMIT:
                raise HTTPException(
                    status_code=401,
                    detail=f"Free guest preview limit ({GUEST_DAILY_LIMIT}/day) reached. Click 'Sign in with LinkedIn' to unlock {USER_DAILY_LIMIT} free runs/day!",
                )

    meta = body.pop("_meta", {}) or {}
    caption_style = meta.get("captionStyle", "executive")
    company_name = meta.get("companyName", "")
    recruiter_email = meta.get("recruiterEmail", "")
    gen_cfg = body.get("generationConfig") or {}
    want_json = gen_cfg.get("responseMimeType") == "application/json"

    style_rules = build_style_instruction(caption_style, company_name, recruiter_email)
    sys_inst = body.get("systemInstruction") or {"parts": []}
    sys_parts = list(sys_inst.get("parts") or [])
    sys_parts.append({"text": style_rules})
    body["systemInstruction"] = {"parts": sys_parts}
    system_text = "\n\n".join(p.get("text", "") for p in sys_parts if p.get("text"))

    user_texts = []
    inline_binary = None
    for msg in body.get("contents", []):
        for part in msg.get("parts", []):
            if part.get("text"):
                txt = part["text"]
                if len(txt) > MAX_JD_CHARS:
                    txt = txt[:MAX_JD_CHARS] + "\n[Truncated for speed]"
                    part["text"] = txt
                user_texts.append(txt)
            if part.get("inlineData"):
                inline_binary = (
                    part["inlineData"].get("mimeType", "application/octet-stream"),
                    part["inlineData"].get("data", ""),
                )

    combined_user_text = "\n\n".join(user_texts)

    # Step 0: SHA-256 Cache check
    cache_hash = None
    if not inline_binary and combined_user_text.strip():
        hasher = hashlib.sha256()
        hasher.update(
            json.dumps(
                {
                    "t": re.sub(r"\s+", " ", combined_user_text.strip().lower()),
                    "s": caption_style,
                    "c": company_name.strip().lower(),
                    "e": recruiter_email.strip().lower(),
                    "j": want_json,
                },
                sort_keys=True,
            ).encode("utf-8")
        )
        cache_hash = hasher.hexdigest()
        cached = cache_get(cache_hash)
        if cached:
            elapsed_ms = int((time.time() - started) * 1000)
            return JSONResponse(content=cached, headers={"X-AI-Provider": f"cache ({elapsed_ms}ms)"})

    def _time_left() -> bool:
        return (time.time() - started) < WATERFALL_TIME_BUDGET

    def _record_usage():
        if user_gemini_key:
            return
        _ip_burst_hits[client_ip].append(now)
        if sess and sess.get("author_urn"):
            _user_hits[sess["author_urn"]].append(now)
        else:
            _guest_hits[client_ip].append(now)

    def _wrap_success(formatted_text: str, provider_label: str):
        resp_obj = {"candidates": [{"content": {"parts": [{"text": formatted_text}]}}]}
        if cache_hash:
            cache_set(cache_hash, resp_obj)
        _record_usage()
        elapsed = round(time.time() - started, 1)
        print(f"[AI OK] provider={provider_label} latency={elapsed}s")
        safe_header = f"{provider_label} ({elapsed}s)".encode("ascii", "ignore").decode("ascii")
        return JSONResponse(content=resp_obj, headers={"X-AI-Provider": safe_header})

    # Step 1: BYO Gemini Key
    if user_gemini_key:
        for model in GEMINI_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_gemini(user_gemini_key, model, body, is_user_key=True)
            if raw:
                formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                if formatted:
                    return _wrap_success(formatted, f"Your Gemini ({model})")
        raise HTTPException(status_code=502, detail="Your personal Gemini API key returned an error or hit quota.")

    # Step 2: Multimodal Route (Screenshots & Scanned Image-Only PDFs)
    if inline_binary:
        mime, b64 = inline_binary
        for ki, gkey in enumerate(GEMINI_API_KEYS):
            for model in GEMINI_MODELS:
                if not _time_left():
                    break
                raw, _ = await _call_gemini(gkey, model, body, key_index=ki)
                if raw:
                    formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                    if formatted:
                        return _wrap_success(formatted, f"Gemini Vision ({model})")

        if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN and mime.startswith("image/") and _time_left():
            cf_url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions"
            raw, _ = await _call_openai_compat(
                "cloudflare", cf_url, CLOUDFLARE_API_TOKEN, CLOUDFLARE_VISION_MODEL,
                system_text, combined_user_text, want_json, inline_image=(mime, b64)
            )
            if raw:
                formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                if formatted:
                    return _wrap_success(formatted, "Cloudflare Vision (Llama-4-Scout)")

        raise HTTPException(
            status_code=429,
            detail="Vision/OCR providers busy right now. Try uploading a text PDF/DOCX or pasting the JD text.",
        )

    # Step 3: High-Capacity Text Waterfall (Fastest & Highest Capacity First)
    # Tier 1: Groq (Sub-second speed, 3 separate 200K TPD pools)
    for gkey in GROQ_API_KEYS:
        for model in GROQ_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "groq", "https://api.groq.com/openai/v1/chat/completions", gkey, model,
                system_text, combined_user_text, want_json
            )
            if raw:
                formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                if formatted:
                    return _wrap_success(formatted, f"Groq ({model.split('/')[-1]})")
                record_provider_error(f"groq:{model}", 422, "Output JSON parse failed")

    # Tier 2: Cloudflare Workers AI (10K neurons/day, 300 RPM, zero data training)
    if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
        cf_url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions"
        for model in CLOUDFLARE_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "cloudflare", cf_url, CLOUDFLARE_API_TOKEN, model,
                system_text, combined_user_text, want_json
            )
            if raw:
                formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                if formatted:
                    return _wrap_success(formatted, f"Cloudflare AI ({model.split('/')[-1]})")
                record_provider_error(f"cloudflare:{model}", 422, "Output JSON parse failed")

    # Tier 3: Mistral Experiment
    for mkey in MISTRAL_API_KEYS:
        for model in MISTRAL_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "mistral", "https://api.mistral.ai/v1/chat/completions", mkey, model,
                system_text, combined_user_text, want_json
            )
            if raw:
                formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                if formatted:
                    return _wrap_success(formatted, f"Mistral ({model})")
                record_provider_error(f"mistral:{model}", 422, "Output JSON parse failed")

    # Tier 4: OpenRouter Free Tier
    for okey in OPENROUTER_API_KEYS:
        for model in OPENROUTER_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "openrouter", "https://openrouter.ai/api/v1/chat/completions", okey, model,
                system_text, combined_user_text, want_json,
                extra_headers={"HTTP-Referer": APP_BASE_URL or "https://hirepost-studio.onrender.com", "X-Title": "HirePost Studio"},
            )
            if raw:
                formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                if formatted:
                    return _wrap_success(formatted, "OpenRouter Free")
                record_provider_error(f"openrouter:{model}", 422, "Output JSON parse failed")

    # Tier 5: Gemini Text Fallback
    for ki, gkey in enumerate(GEMINI_API_KEYS):
        for model in GEMINI_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_gemini(gkey, model, body, key_index=ki)
            if raw:
                formatted = _postprocess_model_output(raw, want_json, caption_style, company_name, recruiter_email, meta)
                if formatted:
                    return _wrap_success(formatted, f"Gemini ({model})")

    summary = ", ".join(f"{k}={v.split(':')[0]}" for k, v in list(_last_provider_errors.items())[:4])
    raise HTTPException(
        status_code=503,
        detail=f"AI providers failed ({summary or 'timeout'}). Open /health to inspect exact key errors.",
    )


# ==============================================================================
# ROUTE: PUBLISH DIRECTLY TO THE LOGGED-IN USER'S OWN LINKEDIN PROFILE
# ==============================================================================
@app.post("/publish-linkedin")
async def publish_linkedin(request: Request):
    verify_same_origin(request)
    try:
        sess = open_session(request.cookies.get(SESSION_COOKIE, ""))
        if not sess:
            raise HTTPException(
                status_code=401,
                detail="Please click 'Sign in with LinkedIn' first so we can publish to your own LinkedIn profile.",
            )

        access_token = sess["access_token"]
        author_urn = sess["author_urn"]
        member_name = sess.get("name", "LinkedIn Member")

        data = await request.json()
        caption = (data.get("caption") or "").strip()
        raw_img = extract_base64_image(data)
        visibility = (data.get("visibility") or "PUBLIC").strip().upper()
        if visibility not in ("PUBLIC", "CONNECTIONS"):
            visibility = "PUBLIC"

        company_name = (data.get("companyName") or "").strip()
        company_org_id = (data.get("companyOrgId") or "").strip()

        if not caption and not raw_img:
            raise HTTPException(status_code=400, detail="Caption or poster image is required.")

        commentary = prepare_linkedin_commentary(caption, company_name, company_org_id)

        image_urn = None
        if raw_img:
            img_bytes, content_type = decode_image_bytes(raw_img)
            init_res = await http_client.post(
                "https://api.linkedin.com/rest/images?action=initializeUpload",
                headers=li_headers(access_token),
                json={"initializeUploadRequest": {"owner": author_urn}},
            )
            if not init_res.is_success:
                raise HTTPException(status_code=init_res.status_code, detail=init_res.text)

            upload_info = init_res.json()["value"]
            upload_url = upload_info["uploadUrl"]
            image_urn = upload_info["image"]

            put_res = await http_client.put(
                upload_url,
                headers={"Authorization": f"Bearer {access_token}", "Content-Type": content_type},
                content=img_bytes,
            )
            if not put_res.is_success:
                raise HTTPException(status_code=put_res.status_code, detail=put_res.text)

        post_payload = {
            "author": author_urn,
            "commentary": commentary,
            "visibility": visibility,
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        if image_urn:
            post_payload["content"] = {"media": {"id": image_urn}}

        post_res = await http_client.post(
            "https://api.linkedin.com/rest/posts",
            headers=li_headers(access_token),
            json=post_payload,
        )
        if not post_res.is_success:
            raise HTTPException(status_code=post_res.status_code, detail=post_res.text)

        post_id = post_res.headers.get("x-restli-id", "")
        post_url = f"https://www.linkedin.com/feed/update/{post_id}" if post_id else ""
        return {
            "status": "published",
            "post_id": post_id,
            "post_url": post_url,
            "visibility": visibility,
            "posted_as": member_name,
        }
    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Unexpected error publishing to LinkedIn.")


# ==============================================================================
# EMPLOYER BRANDING STUDIO: SHARED ASYNC AI WATERFALL (/eb-ai)
# ==============================================================================
def _build_eb_prompts(mode: str, payload: dict) -> tuple[str, str, bool]:
    comp = (payload.get("companyName") or "our organization").strip()
    tagline = (payload.get("tagline") or "").strip()
    tone = (payload.get("tone") or "Warm, authentic, executive").strip()

    base_sys = (
        f"You are an award-winning Employer Branding strategist and LinkedIn content director for {comp}"
        + (f" ({tagline})" if tagline else "")
        + f". Tone: {tone}. Avoid generic corporate clichés, buzzword salad, and excessive emojis. "
        "Write sharp, grounded, human-sounding employer branding content. "
        "Whenever returning JSON, output ONLY valid raw JSON with no markdown fences or extra commentary."
    )

    if mode == "carousel":
        topic = (payload.get("topic") or "Life & Culture at our company").strip()
        notes = (payload.get("notes") or "").strip()
        slide_count = max(4, min(int(payload.get("slideCount") or 5), 7))
        user_p = f"""Create a high-engagement {slide_count}-slide LinkedIn PDF Carousel for {comp}.
Topic: {topic}
Context / Notes: {notes or 'Highlight real people, growth, operational excellence, and culture.'}

Return ONLY valid JSON with this exact schema:
{{
  "deckTitle": "Short crisp title (max 6 words)",
  "slides": [
    {{
      "kicker": "Short 2-3 word label (e.g. CULTURE PILLAR 01)",
      "headline": "Punchy headline (max 9 words)",
      "body": "2 crisp sentences (max 34 words total) with concrete specifics",
      "stat": "Optional short metric or punchy takeaway phrase (max 5 words, or empty string)"
    }}
  ],
  "caption": "Engaging LinkedIn companion post (3 short paragraphs, wrap the opening hook in **double asterisks**, no bullet walls, end with a thoughtful question and 5 CamelCase hashtags starting with #{re.sub(r'[^A-Za-z0-9]', '', comp) or 'EmployerBrand'} #LifeAtWork)."
}}
Ensure slides array has EXACTLY {slide_count} slides: Slide 1 is the Cover Hook, middle slides are concrete insights/stories, and the final slide is a warm CTA inviting readers to follow {comp} or explore careers."""
        return base_sys, user_p, True

    if mode == "milestone":
        occasion = (payload.get("occasion") or "New Joiner Welcome").strip()
        person = (payload.get("personName") or "Team Member").strip()
        role = (payload.get("personRole") or "").strip()
        dept = (payload.get("department") or "").strip()
        years = (payload.get("yearsOrBadge") or "").strip()
        facts = (payload.get("facts") or "").strip()
        user_p = f"""Create an authentic People & Milestone spotlight for {comp}.
Occasion: {occasion}
Employee Name: {person}
Role / Title: {role}
Department / Location: {dept}
Milestone / Award Badge: {years}
Key Facts / Quote / Achievements: {facts or 'Warmly celebrate their contribution and impact.'}

Return ONLY valid JSON with this exact schema:
{{
  "badgeText": "Short uppercase card badge (2-4 words, e.g. WELCOME ABOARD or 5 YEARS STRONG)",
  "headline": "Warm card headline (max 8 words)",
  "quote": "A memorable 1-2 sentence quote or appreciation highlight for the poster card (max 24 words)",
  "caption": "Warm, human LinkedIn spotlight post (3 crisp paragraphs, bold the opening line and {person}'s name using **double asterisks**, mention {comp} naturally, end with 5 clean CamelCase hashtags)."
}}"""
        return base_sys, user_p, True

    if mode == "event_story":
        event_title = (payload.get("eventTitle") or "Team Milestone & Culture Moment").strip()
        location = (payload.get("location") or "").strip()
        context = (payload.get("context") or "").strip()
        has_image = bool(payload.get("imageBase64"))
        user_p = f"""Create an authentic LinkedIn culture story and branded poster overlay copy for {comp}.
Event / Moment: {event_title}
Location / Date: {location}
Context from HR: {context}
{"Carefully observe the attached event photo and ground the story in real visual details you see (energy, teamwork, setting) without inventing names." if has_image else ""}

Return ONLY valid JSON with this exact schema:
{{
  "badgeText": "Short 2-3 word uppercase tag (e.g. CULTURE IN ACTION, TOWNHALL 2026, CSR DRIVE)",
  "headline": "Punchy photo overlay headline (max 8 words)",
  "subheadline": "1 crisp supporting line (max 14 words)",
  "caption": "Story-driven LinkedIn post (3 short paragraphs, bold the opening hook in **double asterisks**, mention {comp}, celebrate the people behind the moment, end with 5 clean CamelCase hashtags)."
}}"""
        return base_sys, user_p, True

    if mode == "calendar":
        month = (payload.get("month") or "Next 30 Days").strip()
        pillars = (payload.get("pillars") or "People & Culture, Leadership & Growth, Safety & Operational Excellence, Employee Stories").strip()
        audience = (payload.get("audience") or "Prospective talent, clients, and current employees").strip()
        region = (payload.get("region") or "India").strip()
        user_p = f"""Design a practical, high-reach 30-day Employer Branding LinkedIn Calendar (12 posts — 3 per week) for {comp}.
Target Month / Period: {month}
Core EVP Pillars: {pillars}
Target Audience: {audience}
Region / Cultural Context: {region}

Return ONLY valid JSON with this exact schema:
{{
  "monthTitle": "{month} Employer Branding Plan",
  "posts": [
    {{
      "slot": "Week 1 • Tue",
      "pillar": "EVP pillar name",
      "format": "One of: PDF Carousel | Milestone Spotlight | Photo Story | Leadership Text | Employee Advocacy",
      "topic": "Specific, non-generic post idea (max 12 words)",
      "hook": "Scroll-stopping opening line ready for LinkedIn (max 18 words)",
      "cta": "Concrete call to action (max 10 words)",
      "hashtags": "#Tag1 #Tag2 #Tag3 #Tag4"
    }}
  ]
}}
Generate EXACTLY 12 diverse, realistic posts tailored to {comp}."""
        return base_sys, user_p, True

    if mode == "advocacy":
        update = (payload.get("updateText") or "").strip()
        single_voice = (payload.get("singleVoice") or "").strip()
        if single_voice:
            user_p = f"""Rewrite this company update for {comp} as a fresh, unique LinkedIn post in a genuine "{single_voice}" voice so it never looks copy-pasted from colleagues.
Company Update / Brief:
{update}

Return ONLY valid JSON:
{{
  "caption": "Complete LinkedIn post (3 short paragraphs, bold the opening hook in **double asterisks**, mention {comp} naturally, end with 4-5 CamelCase hashtags)."
}}"""
            return base_sys, user_p, True

        user_p = f"""Turn this company update for {comp} into 3 COMPLETELY DIFFERENT LinkedIn advocacy posts so leaders and employees can share it in their own authentic voices without sounding copy-pasted.
Company Update / Brief:
{update}

Return ONLY valid JSON with this exact schema:
{{
  "campaignTitle": "Short campaign label (max 6 words)",
  "cxo": "Executive/Leadership perspective post (strategic vision, industry impact, bold opening hook with **double asterisks**, 4-5 hashtags)",
  "manager": "Hiring Manager / Team Lead perspective (team pride, execution craft, what makes this group special, bold opening hook with **double asterisks**, 4-5 hashtags)",
  "employee": "Peer / Employee perspective (personal pride, behind-the-scenes camaraderie, warm grounded tone, bold opening hook with **double asterisks**, 4-5 hashtags)"
}}"""
        return base_sys, user_p, True

    if mode == "review_reply":
        platform = (payload.get("platform") or "Glassdoor / AmbitionBox").strip()
        rating = (payload.get("rating") or "3/5").strip()
        review_text = (payload.get("reviewText") or "").strip()
        contact_email = (payload.get("contactEmail") or "").strip()
        user_p = f"""You are responding on behalf of People & Culture at {comp} to an employer review on {platform} (Rating: {rating}).
Review Text:
{review_text}
Optional HR Contact Email: {contact_email or 'None provided'}

Write a grounded, empathetic, transparent, non-defensive reply that validates specific points raised without making legal promises or sounding like a copy-paste PR template. Also extract internal HR action themes.

Return ONLY valid JSON with this exact schema:
{{
  "reply": "Ready-to-publish official employer response (2-3 concise, warm, respectful paragraphs)",
  "sentiment": "Positive | Mixed | Constructive | Critical",
  "themes": ["2 to 4 short HR root-cause tags, e.g. Shift Scheduling, Career Progression, Manager Feedback"],
  "internalAction": "1 concrete, realistic internal HR follow-up recommendation for leadership"
}}"""
        return base_sys, user_p, True

    raise HTTPException(status_code=400, detail=f"Unsupported Employer Branding mode: {mode}")


def _format_eb_json(mode: str, raw_text: str) -> dict | None:
    try:
        cleaned = _extract_json_block(raw_text)
        obj = json.loads(cleaned)
        if not isinstance(obj, dict):
            return None
        # Convert **bold** to LinkedIn Unicode bold on all caption/post fields
        for k in ("caption", "cxo", "manager", "employee"):
            if isinstance(obj.get(k), str) and obj[k].strip():
                obj[k] = apply_markdown_bold(obj[k].strip())
        if mode == "carousel" and not isinstance(obj.get("slides"), list):
            return None
        if mode == "calendar" and not isinstance(obj.get("posts"), list):
            return None
        return obj
    except Exception:
        return None


@app.post("/eb-ai")
async def employer_brand_ai(request: Request):
    started = time.time()
    payload = await request.json()
    mode = (payload.get("mode") or "").strip().lower()
    user_gemini_key = (request.headers.get("x-user-gemini-key") or "").strip()

    if not user_gemini_key and not has_any_ai_provider():
        raise HTTPException(status_code=503, detail="No AI providers configured on server.")

    sess = open_session(request.cookies.get(SESSION_COOKIE, ""))
    client_ip = get_client_ip(request)
    now = time.time()

    if not user_gemini_key:
        _ip_burst_hits[client_ip] = [t for t in _ip_burst_hits[client_ip] if now - t < 3600]
        if len(_ip_burst_hits[client_ip]) >= IP_HOURLY_BURST:
            raise HTTPException(status_code=429, detail="Network burst limit reached. Please try again in a few minutes.")

        if sess and sess.get("author_urn"):
            urn = sess["author_urn"]
            _user_hits[urn] = [t for t in _user_hits[urn] if now - t < 86400]
            if len(_user_hits[urn]) >= USER_DAILY_LIMIT:
                raise HTTPException(
                    status_code=429,
                    detail=f"You have reached your {USER_DAILY_LIMIT} daily AI runs. Add your own free key in Brand Studio for unlimited runs.",
                )
        else:
            _guest_hits[client_ip] = [t for t in _guest_hits[client_ip] if now - t < 86400]
            if len(_guest_hits[client_ip]) >= GUEST_DAILY_LIMIT:
                raise HTTPException(
                    status_code=401,
                    detail=f"Free guest preview limit ({GUEST_DAILY_LIMIT}/day) reached. Click 'Sign in with LinkedIn' to unlock {USER_DAILY_LIMIT} free runs/day!",
                )

    system_text, user_text, _ = _build_eb_prompts(mode, payload)
    if len(user_text) > MAX_JD_CHARS:
        user_text = user_text[:MAX_JD_CHARS]

    inline_image = None
    raw_img_b64 = (payload.get("imageBase64") or "").strip()
    if raw_img_b64:
        img_mime = (payload.get("imageMimeType") or "image/jpeg").strip()
        if raw_img_b64.startswith("data:"):
            hdr, _, raw_img_b64 = raw_img_b64.partition(",")
            mm = re.search(r"data:([^;]+)", hdr)
            if mm:
                img_mime = mm.group(1)
        inline_image = (img_mime, raw_img_b64)

    # Check SHA-256 cache (skip for singleVoice rewrites & images so rewrites stay fresh)
    cache_hash = None
    if not inline_image and not payload.get("singleVoice"):
        hasher = hashlib.sha256()
        hasher.update(json.dumps({"m": mode, "s": system_text, "u": user_text}, sort_keys=True).encode("utf-8"))
        cache_hash = "eb:" + hasher.hexdigest()
        cached = cache_get(cache_hash)
        if cached:
            elapsed_ms = int((time.time() - started) * 1000)
            return JSONResponse(content=cached, headers={"X-AI-Provider": f"cache ({elapsed_ms}ms)"})

    def _time_left() -> bool:
        return (time.time() - started) < WATERFALL_TIME_BUDGET

    def _record_usage():
        if user_gemini_key:
            return
        _ip_burst_hits[client_ip].append(now)
        if sess and sess.get("author_urn"):
            _user_hits[sess["author_urn"]].append(now)
        else:
            _guest_hits[client_ip].append(now)

    def _wrap_eb_success(result_obj: dict, provider_label: str):
        out = {"result": result_obj, "provider": provider_label}
        if cache_hash:
            cache_set(cache_hash, out)
        _record_usage()
        elapsed = round(time.time() - started, 1)
        print(f"[EB-AI OK] mode={mode} provider={provider_label} latency={elapsed}s")
        safe_header = f"{provider_label} ({elapsed}s)".encode("ascii", "ignore").decode("ascii")
        return JSONResponse(content=out, headers={"X-AI-Provider": safe_header})

    def _build_gemini_body():
        parts = []
        if inline_image:
            parts.append({"inlineData": {"mimeType": inline_image[0], "data": inline_image[1]}})
        parts.append({"text": user_text})
        return {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.65},
        }

    # BYO Gemini Key
    if user_gemini_key:
        gbody = _build_gemini_body()
        for model in GEMINI_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_gemini(user_gemini_key, model, gbody, is_user_key=True)
            if raw:
                parsed = _format_eb_json(mode, raw)
                if parsed:
                    return _wrap_eb_success(parsed, f"Your Gemini ({model})")
        raise HTTPException(status_code=502, detail="Your personal Gemini key failed or hit quota.")

    # Multimodal Vision Route (Event Photo-to-Story)
    if inline_image:
        if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN and _time_left():
            cf_url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions"
            raw, _ = await _call_openai_compat(
                "cloudflare", cf_url, CLOUDFLARE_API_TOKEN, CLOUDFLARE_VISION_MODEL,
                system_text, user_text, True, inline_image=inline_image
            )
            if raw:
                parsed = _format_eb_json(mode, raw)
                if parsed:
                    return _wrap_eb_success(parsed, "Cloudflare Vision (Llama-4-Scout)")

        gbody = _build_gemini_body()
        for ki, gkey in enumerate(GEMINI_API_KEYS):
            for model in GEMINI_MODELS:
                if not _time_left():
                    break
                raw, _ = await _call_gemini(gkey, model, gbody, key_index=ki)
                if raw:
                    parsed = _format_eb_json(mode, raw)
                    if parsed:
                        return _wrap_eb_success(parsed, f"Gemini Vision ({model})")

    # Text Waterfall: Groq -> Cloudflare -> Mistral -> OpenRouter -> Gemini
    for gkey in GROQ_API_KEYS:
        for model in GROQ_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "groq", "https://api.groq.com/openai/v1/chat/completions", gkey, model,
                system_text, user_text, True
            )
            if raw:
                parsed = _format_eb_json(mode, raw)
                if parsed:
                    return _wrap_eb_success(parsed, f"Groq ({model.split('/')[-1]})")
                record_provider_error(f"groq:{model}", 422, "EB JSON parse failed")

    if CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN:
        cf_url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions"
        for model in CLOUDFLARE_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "cloudflare", cf_url, CLOUDFLARE_API_TOKEN, model,
                system_text, user_text, True
            )
            if raw:
                parsed = _format_eb_json(mode, raw)
                if parsed:
                    return _wrap_eb_success(parsed, f"Cloudflare AI ({model.split('/')[-1]})")
                record_provider_error(f"cloudflare:{model}", 422, "EB JSON parse failed")

    for mkey in MISTRAL_API_KEYS:
        for model in MISTRAL_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "mistral", "https://api.mistral.ai/v1/chat/completions", mkey, model,
                system_text, user_text, True
            )
            if raw:
                parsed = _format_eb_json(mode, raw)
                if parsed:
                    return _wrap_eb_success(parsed, f"Mistral ({model})")
                record_provider_error(f"mistral:{model}", 422, "EB JSON parse failed")

    for okey in OPENROUTER_API_KEYS:
        for model in OPENROUTER_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_openai_compat(
                "openrouter", "https://openrouter.ai/api/v1/chat/completions", okey, model,
                system_text, user_text, True,
                extra_headers={"HTTP-Referer": APP_BASE_URL or "https://hirepost-studio.onrender.com", "X-Title": "BrandPulse Studio"},
            )
            if raw:
                parsed = _format_eb_json(mode, raw)
                if parsed:
                    return _wrap_eb_success(parsed, "OpenRouter Free")

    gbody = _build_gemini_body()
    for ki, gkey in enumerate(GEMINI_API_KEYS):
        for model in GEMINI_MODELS:
            if not _time_left():
                break
            raw, _ = await _call_gemini(gkey, model, gbody, key_index=ki)
            if raw:
                parsed = _format_eb_json(mode, raw)
                if parsed:
                    return _wrap_eb_success(parsed, f"Gemini ({model})")

    summary = ", ".join(f"{k}={v.split(':')[0]}" for k, v in list(_last_provider_errors.items())[:4])
    raise HTTPException(status_code=503, detail=f"AI providers busy ({summary or 'timeout'}). Try again in a moment.")


# ==============================================================================
# ROUTE: PUBLISH MULTI-SLIDE PDF CAROUSEL TO LINKEDIN (/publish-linkedin-document)
# ==============================================================================
@app.post("/publish-linkedin-document")
async def publish_linkedin_document(request: Request):
    verify_same_origin(request)
    try:
        sess = open_session(request.cookies.get(SESSION_COOKIE, ""))
        if not sess:
            raise HTTPException(status_code=401, detail="Please click 'Sign in with LinkedIn' first.")

        access_token = sess["access_token"]
        author_urn = sess["author_urn"]
        member_name = sess.get("name", "LinkedIn Member")

        data = await request.json()
        caption = (data.get("caption") or "").strip()
        pdf_b64 = (data.get("pdfBase64") or "").strip()
        doc_title = (data.get("title") or "Employer Brand Carousel").strip()[:120]
        visibility = (data.get("visibility") or "PUBLIC").strip().upper()
        if visibility not in ("PUBLIC", "CONNECTIONS"):
            visibility = "PUBLIC"

        company_name = (data.get("companyName") or "").strip()
        company_org_id = (data.get("companyOrgId") or "").strip()

        if not pdf_b64:
            raise HTTPException(status_code=400, detail="PDF carousel data is missing.")

        if pdf_b64.startswith("data:"):
            _, _, pdf_b64 = pdf_b64.partition(",")
        pdf_b64 = re.sub(r"\s+", "", pdf_b64)
        missing_pad = len(pdf_b64) % 4
        if missing_pad:
            pdf_b64 += "=" * (4 - missing_pad)
        pdf_bytes = base64.b64decode(pdf_b64)

        init_res = await http_client.post(
            "https://api.linkedin.com/rest/documents?action=initializeUpload",
            headers=li_headers(access_token),
            json={"initializeUploadRequest": {"owner": author_urn}},
        )
        if not init_res.is_success:
            raise HTTPException(
                status_code=init_res.status_code,
                detail=f"LinkedIn Document upload init failed ({init_res.status_code}). You can still click 'Download PDF Carousel' and attach it directly on LinkedIn.",
            )

        upload_info = init_res.json().get("value") or {}
        upload_url = upload_info.get("uploadUrl")
        document_urn = upload_info.get("document")
        if not upload_url or not document_urn:
            raise HTTPException(status_code=502, detail="LinkedIn did not return a document upload URL.")

        put_res = await http_client.put(
            upload_url,
            headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/pdf"},
            content=pdf_bytes,
        )
        if not put_res.is_success:
            raise HTTPException(status_code=put_res.status_code, detail="LinkedIn rejected the PDF binary upload.")

        commentary = prepare_linkedin_commentary(caption, company_name, company_org_id)
        post_payload = {
            "author": author_urn,
            "commentary": commentary,
            "visibility": visibility,
            "distribution": {
                "feedDistribution": "MAIN_FEED",
                "targetEntities": [],
                "thirdPartyDistributionChannels": [],
            },
            "content": {"media": {"title": doc_title, "id": document_urn}},
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        post_res = await http_client.post(
            "https://api.linkedin.com/rest/posts",
            headers=li_headers(access_token),
            json=post_payload,
        )
        if not post_res.is_success:
            raise HTTPException(status_code=post_res.status_code, detail=post_res.text[:300])

        post_id = post_res.headers.get("x-restli-id", "")
        post_url = f"https://www.linkedin.com/feed/update/{post_id}" if post_id else ""
        return {
            "status": "published",
            "post_id": post_id,
            "post_url": post_url,
            "visibility": visibility,
            "posted_as": member_name,
        }
    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Unexpected error publishing PDF carousel to LinkedIn.")


# ==============================================================================
# ROUTE: SSRF-SAFE MICROSOFT TEAMS / POWER AUTOMATE WEBHOOK RELAY (/publish-teams)
# ==============================================================================
ALLOWED_TEAMS_SUFFIXES = (
    ".webhook.office.com",
    ".logic.azure.com",
    ".powerplatform.com",
    ".api.powerplatform.com",
)


@app.post("/publish-teams")
async def publish_teams(request: Request):
    verify_same_origin(request)
    data = await request.json()
    webhook_url = (data.get("webhookUrl") or "").strip()
    title = (data.get("title") or "Employer Brand Spotlight").strip()[:160]
    subtitle = (data.get("subtitle") or "").strip()[:160]
    message = (data.get("message") or "").strip()[:3000]

    parsed = urlparse(webhook_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not any(host.endswith(suf) for suf in ALLOWED_TEAMS_SUFFIXES):
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid Microsoft Teams / Power Automate HTTPS webhook URL (*.webhook.office.com, *.logic.azure.com, or *.powerplatform.com).",
        )

    card_payload = {
        "type": "message",
        "attachments": [
            {
                "contentType": "application/vnd.microsoft.card.adaptive",
                "content": {
                    "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                    "type": "AdaptiveCard",
                    "version": "1.4",
                    "body": [
                        {"type": "TextBlock", "text": title, "weight": "Bolder", "size": "Large", "wrap": True},
                        *([{"type": "TextBlock", "text": subtitle, "isSubtle": True, "spacing": "None", "wrap": True}] if subtitle else []),
                        {"type": "TextBlock", "text": message, "wrap": True, "spacing": "Medium"},
                    ],
                },
            }
        ],
    }

    try:
        res = await http_client.post(webhook_url, json=card_payload, headers={"Content-Type": "application/json"})
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Teams webhook: {str(exc)[:120]}")

    if not res.is_success:
        raise HTTPException(status_code=res.status_code, detail=f"Teams webhook returned HTTP {res.status_code}.")

    return {"status": "sent", "http_status": res.status_code}
