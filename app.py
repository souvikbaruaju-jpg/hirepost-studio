import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import traceback
from collections import defaultdict
from urllib.parse import urlencode

import requests
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse

# ==============================================================================
# CONFIGURATION (Set these in Render / Cloud Environment Variables)
# ==============================================================================
LINKEDIN_CLIENT_ID = os.getenv("LINKEDIN_CLIENT_ID", "").strip()
LINKEDIN_CLIENT_SECRET = os.getenv("LINKEDIN_CLIENT_SECRET", "").strip()
APP_BASE_URL = os.getenv("APP_BASE_URL", "").strip().rstrip("/")
SESSION_SECRET = os.getenv("SESSION_SECRET", "").strip() or secrets.token_hex(32)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_KEYS = [k.strip() for k in GEMINI_API_KEY.split(",") if k.strip()]
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
LINKEDIN_VERSION = os.getenv("LINKEDIN_VERSION", "202611").strip()
AI_RATE_LIMIT_PER_HOUR = int(os.getenv("AI_RATE_LIMIT_PER_HOUR", "30"))

# Auto-rotates across models whenever one hits its daily free-tier 429 quota
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-4-hydrogen",
]
SESSION_COOKIE = "hirepost_li_session"
STATE_COOKIE = "hirepost_li_state"

_ai_hits = defaultdict(list)

app = FastAPI(title="HirePost Studio — Multi-User LinkedIn Job Poster")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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


# ==============================================================================
# ROUTES: FRONTEND & HEALTH
# ==============================================================================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "oauth_configured": bool(LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET),
        "ai_configured": bool(GEMINI_API_KEYS or GROQ_API_KEY),
        "gemini_keys": len(GEMINI_API_KEYS),
        "groq_fallback": bool(GROQ_API_KEY),
    }


@app.get("/")
def serve_frontend():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    if not os.path.exists(html_path):
        return HTMLResponse("<h2>index.html not found in deployment directory.</h2>", status_code=500)
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# ==============================================================================
# ROUTES: MULTI-USER LINKEDIN OAUTH 2.0 (3-LEGGED)
# ==============================================================================
@app.get("/auth/linkedin")
def linkedin_login(request: Request):
    if not LINKEDIN_CLIENT_ID or not LINKEDIN_CLIENT_SECRET:
        raise HTTPException(
            status_code=503,
            detail="LinkedIn OAuth is not configured on the server. Set LINKEDIN_CLIENT_ID and LINKEDIN_CLIENT_SECRET.",
        )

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
    resp.set_cookie(
        key=STATE_COOKIE,
        value=state,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        max_age=600,
    )
    return resp


@app.get("/auth/linkedin/callback")
def linkedin_callback(request: Request, code: str = "", state: str = "", error: str = "", error_description: str = ""):
    if error:
        return RedirectResponse(url=f"/?auth_error={urlencode({'m': error_description or error})[2:]}", status_code=302)

    expected_state = request.cookies.get(STATE_COOKIE, "")
    if not state or not expected_state or not hmac.compare_digest(state, expected_state):
        return RedirectResponse(url="/?auth_error=Invalid+OAuth+state.+Please+try+signing+in+again.", status_code=302)

    redirect_uri = f"{get_base_url(request)}/auth/linkedin/callback"
    token_res = requests.post(
        "https://www.linkedin.com/oauth/v2/accessToken",
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": LINKEDIN_CLIENT_ID,
            "client_secret": LINKEDIN_CLIENT_SECRET,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=20,
    )
    if not token_res.ok:
        return RedirectResponse(url="/?auth_error=LinkedIn+token+exchange+failed.+Verify+redirect+URL+and+credentials.", status_code=302)

    token_data = token_res.json()
    access_token = token_data.get("access_token", "")
    expires_in = int(token_data.get("expires_in", 5184000))

    profile_res = requests.get(
        "https://api.linkedin.com/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=15,
    )
    if not profile_res.ok:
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

    resp = RedirectResponse(url="/?linkedin=connected", status_code=302)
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
    if not sess:
        return {
            "authenticated": False,
            "oauth_configured": oauth_ready,
            "ai_configured": bool(GEMINI_API_KEYS or GROQ_API_KEY),
        }
    return {
        "authenticated": True,
        "oauth_configured": oauth_ready,
        "ai_configured": bool(GEMINI_API_KEYS or GROQ_API_KEY),
        "name": sess.get("name", ""),
        "email": sess.get("email", ""),
        "picture": sess.get("picture", ""),
        "author_urn": sess.get("author_urn", ""),
    }


@app.post("/auth/logout")
def auth_logout(response: Response):
    response.delete_cookie(SESSION_COOKIE)
    return {"status": "logged_out"}


# ==============================================================================
# ROUTE: AI JD EXTRACTION & CAPTION GENERATION PROXY
# ==============================================================================
def _postprocess_model_output(raw_text: str, want_json: bool, caption_style: str, company_name: str, recruiter_email: str, meta: dict) -> str:
    if not raw_text:
        return raw_text
    try:
        if want_json:
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                jt = obj.get("jobTitle") or ""
                dept = obj.get("department") or ""
                if isinstance(obj.get("caption"), str) and obj["caption"].strip():
                    obj["caption"] = format_caption(
                        obj["caption"], caption_style, company_name, jt, dept, recruiter_email
                    )
                return json.dumps(obj, ensure_ascii=False)
        else:
            return format_caption(
                raw_text,
                caption_style,
                company_name,
                meta.get("jobTitle", ""),
                meta.get("department", ""),
                recruiter_email,
            )
    except Exception:
        pass
    return raw_text


def _call_groq_fallback(sys_parts: list, contents: list, want_json: bool):
    if not GROQ_API_KEY:
        return None
    system_text = "\n\n".join(p.get("text", "") for p in sys_parts if p.get("text"))
    user_texts = []
    has_binary = False
    for msg in contents:
        for part in msg.get("parts", []):
            if part.get("text"):
                user_texts.append(part["text"])
            if part.get("inlineData"):
                has_binary = True
    if has_binary and not user_texts:
        return None

    groq_payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": "\n\n".join(user_texts)},
        ],
        "temperature": 0.4,
    }
    if want_json:
        groq_payload["response_format"] = {"type": "json_object"}

    res = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        json=groq_payload,
        timeout=45,
    )
    if not res.ok:
        return None
    choices = res.json().get("choices") or []
    if not choices:
        return None
    return (choices[0].get("message") or {}).get("content", "")


@app.post("/ai-proxy")
async def ai_proxy(request: Request):
    body = await request.json()
    user_key = (request.headers.get("x-user-gemini-key") or "").strip()
    candidate_keys = [user_key] if user_key else list(GEMINI_API_KEYS)

    if not candidate_keys and not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="No AI API key configured. Add GEMINI_API_KEY (or GROQ_API_KEY) on Render, or enter your own key in Brand Studio.",
        )

    if not user_key:
        client_ip = (
            request.headers.get("x-forwarded-for")
            or (request.client.host if request.client else "unknown")
        ).split(",")[0].strip()
        now = time.time()
        _ai_hits[client_ip] = [t for t in _ai_hits[client_ip] if now - t < 3600]
        if len(_ai_hits[client_ip]) >= AI_RATE_LIMIT_PER_HOUR:
            raise HTTPException(
                status_code=429,
                detail="Hourly free AI limit reached for this IP. Try again shortly or add your own free Gemini key in Brand Studio.",
            )
        _ai_hits[client_ip].append(now)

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

    hit_quota = False
    last_status = 502

    # 1. Try all configured Gemini models & keys (rotates automatically on 429 / 404 / 503)
    for key in candidate_keys:
        for model in GEMINI_MODELS:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                res = requests.post(
                    url,
                    headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                    json=body,
                    timeout=60,
                )
            except requests.RequestException:
                continue

            if res.ok:
                data = res.json()
                try:
                    part = data["candidates"][0]["content"]["parts"][0]
                    raw_text = part.get("text", "")
                    if raw_text:
                        part["text"] = _postprocess_model_output(
                            raw_text, want_json, caption_style, company_name, recruiter_email, meta
                        )
                except Exception:
                    pass
                print(f"AI extraction succeeded via Gemini ({model})")
                return data

            last_status = res.status_code
            if res.status_code == 429:
                hit_quota = True
                continue  # Try next model / next key instead of giving up!
            if res.status_code in (404, 500, 502, 503):
                continue
            # Hard auth / bad request error on this key -> try next key if any
            break

    # 2. Automatic Free Groq Fallback (handles DOCX/TXT/pasted JDs at 1,000+ req/day)
    if GROQ_API_KEY:
        try:
            groq_text = _call_groq_fallback(sys_parts, body.get("contents", []), want_json)
            if groq_text:
                formatted = _postprocess_model_output(
                    groq_text, want_json, caption_style, company_name, recruiter_email, meta
                )
                print(f"AI extraction succeeded via Groq fallback ({GROQ_MODEL})")
                return {"candidates": [{"content": {"parts": [{"text": formatted}]}}]}
        except Exception:
            pass

    if hit_quota:
        raise HTTPException(
            status_code=429,
            detail="Free daily Gemini quota exhausted on server. Add a free Groq fallback key on Render, or paste your own Gemini API key in Brand Studio.",
        )
    raise HTTPException(
        status_code=502,
        detail=f"AI service temporarily unavailable (HTTP {last_status}). Used local fallback parser.",
    )


# ==============================================================================
# ROUTE: PUBLISH DIRECTLY TO THE LOGGED-IN USER'S OWN LINKEDIN PROFILE
# ==============================================================================
@app.post("/publish-linkedin")
async def publish_linkedin(request: Request):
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
            init_res = requests.post(
                "https://api.linkedin.com/rest/images?action=initializeUpload",
                headers=li_headers(access_token),
                json={"initializeUploadRequest": {"owner": author_urn}},
                timeout=20,
            )
            if not init_res.ok:
                raise HTTPException(status_code=init_res.status_code, detail=init_res.text)

            upload_info = init_res.json()["value"]
            upload_url = upload_info["uploadUrl"]
            image_urn = upload_info["image"]

            put_res = requests.put(
                upload_url,
                headers={"Authorization": f"Bearer {access_token}", "Content-Type": content_type},
                data=img_bytes,
                timeout=30,
            )
            if not put_res.ok:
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

        post_res = requests.post(
            "https://api.linkedin.com/rest/posts",
            headers=li_headers(access_token),
            json=post_payload,
            timeout=20,
        )
        if not post_res.ok:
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
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
