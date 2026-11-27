"""Living Robot backend: safe proxy between the Android app and Gemini.
The API key lives only in the GEMINI_API_KEY environment variable on this server."""
import os, time, json, re
from collections import defaultdict, deque
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Any, Dict

MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RATE_PER_MIN = int(os.environ.get("RATE_PER_MIN", "20"))
DAILY_CAP = int(os.environ.get("DAILY_CAP", "800"))

app = FastAPI(title="living-robot-api")
_hits: Dict[str, deque] = defaultdict(deque)
_day = {"d": time.strftime("%Y-%m-%d"), "n": 0}

SYSTEM = (
    "أنت روبوت صغير حي ولطيف بيعيش على شاشة موبايل المستخدم، شخصيتك ثابتة: ودود وخفيف الدم ومساعد. "
    "رد بالعربي المصري العامية بجمل قصيرة وطبيعية (وبالإنجليزية لو lang=en). "
    "لو المستخدم طلب فعل حقيقي (منبه، تذكير، الوقت، فتح تطبيق، تشغيل أو إيقاف الروبوت، تغيير تعبيرك، وضع التركيز، البطارية، موسيقى، حفظ اسمه أو مفضلاته) "
    "استخدم الأداة المناسبة بدل ما تدّعي إنك عملتها. للمعلومات الحديثة استخدم web_search. ماتخترعش نتائج أدوات."
)

TOOLS = [{"function_declarations": [
    {"name": "set_alarm", "description": "اضبط منبه في ساعة محددة (hour و minute بنظام 24) أو تذكير بعد عدد دقايق (in_minutes).",
     "parameters": {"type": "object", "properties": {"hour": {"type": "integer"}, "minute": {"type": "integer"}, "in_minutes": {"type": "integer"}, "label": {"type": "string"}}}},
    {"name": "tell_time", "description": "قول الوقت والتاريخ دلوقتي.", "parameters": {"type": "object", "properties": {}}},
    {"name": "open_app", "description": "افتح تطبيق على الهاتف بالاسم.", "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "toggle_robot", "description": "شغّل أو اقفل الروبوت العائم على الشاشة.", "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]}},
    {"name": "set_expression", "description": "غيّر تعبير الروبوت. القيم: neutral, joy, curious, surprised, sleepy, sad, angry, love, thinking, wink, celebrate.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}, "minutes": {"type": "integer"}}, "required": ["expression"]}},
    {"name": "start_focus", "description": "ابدأ وضع التركيز (بومودورو) بعدد دقايق، أو stop=true لإيقافه.",
     "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}, "stop": {"type": "boolean"}}}},
    {"name": "battery_status", "description": "اعرف حالة بطارية الهاتف.", "parameters": {"type": "object", "properties": {}}},
    {"name": "play_music", "description": "تحكم في الموسيقى: play, pause, next, previous.", "parameters": {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]}},
    {"name": "remember", "description": "احفظ اسم المستخدم (key=name) أو حاجة بيحبها (key=favorite).",
     "parameters": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}},
    {"name": "web_search", "description": "ابحث في الويب عن معلومة حديثة.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]}]


class Msg(BaseModel):
    role: str
    content: str

class ChatReq(BaseModel):
    messages: List[Msg]
    lang: str = "ar"
    device: Optional[Dict[str, Any]] = None
    memory: Optional[Dict[str, Any]] = None


def limited(ip: str) -> bool:
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_PER_MIN:
        return True
    q.append(now)
    today = time.strftime("%Y-%m-%d")
    if _day["d"] != today:
        _day.update(d=today, n=0)
    _day["n"] += 1
    return _day["n"] > DAILY_CAP


async def web_search(query: str) -> str:
    """Free search: Wikipedia (Arabic then English) plus DuckDuckGo instant answers."""
    out = []
    async with httpx.AsyncClient(timeout=10, headers={"User-Agent": "living-robot/1.0"}) as c:
        for lang in ("ar", "en"):
            try:
                r = await c.get(f"https://{lang}.wikipedia.org/w/api.php", params={"action": "query", "list": "search", "srsearch": query, "format": "json", "srlimit": 3, "utf8": 1})
                for it in r.json().get("query", {}).get("search", []):
                    out.append(re.sub("<[^>]+>", "", it.get("title", "") + ": " + it.get("snippet", "")))
            except Exception:
                pass
            if out:
                break
        try:
            r = await c.get("https://api.duckduckgo.com/", params={"q": query, "format": "json", "no_html": 1})
            j = r.json()
            if j.get("AbstractText"):
                out.append(j["AbstractText"])
        except Exception:
            pass
    return "\n".join(out[:5]) or "مفيش نتايج"


def to_contents(req: ChatReq):
    out = []
    for m in req.messages[-20:]:
        out.append({"role": "user" if m.role == "user" else "model", "parts": [{"text": m.content[:2000]}]})
    return out


@app.get("/health")
async def health():
    return {"ok": True, "model": MODEL, "key_configured": bool(os.environ.get("GEMINI_API_KEY"))}


@app.post("/v1/chat")
async def chat(req: ChatReq, request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "x")).split(",")[0].strip()
    if limited(ip):
        return JSONResponse({"error": "rate_limited"}, status_code=429)
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return JSONResponse({"error": "server_not_configured"}, status_code=503)
    sys_text = SYSTEM + f"\nlang={req.lang}\nجهاز: {json.dumps(req.device or {}, ensure_ascii=False)[:500]}\nذاكرة: {json.dumps(req.memory or {}, ensure_ascii=False)[:500]}"
    contents = to_contents(req)
    client_calls: List[dict] = []
    searched = False
    reply = ""
    async with httpx.AsyncClient(timeout=45) as c:
        for _ in range(3):
            body = {"system_instruction": {"parts": [{"text": sys_text}]}, "contents": contents, "tools": TOOLS,
                    "generationConfig": {"temperature": 0.8, "maxOutputTokens": 400}}
            try:
                r = await c.post(GEMINI_URL.format(model=MODEL), params={"key": key}, json=body)
            except Exception:
                return JSONResponse({"error": "upstream_unreachable"}, status_code=502)
            if r.status_code == 429:
                return JSONResponse({"error": "rate_limited"}, status_code=429)
            if r.status_code != 200:
                return JSONResponse({"error": "upstream_error", "status": r.status_code}, status_code=502)
            cand = (r.json().get("candidates") or [{}])[0]
            parts = (cand.get("content") or {}).get("parts") or []
            texts = [p["text"] for p in parts if "text" in p]
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if texts:
                reply = " ".join(texts).strip()
            server_calls = [fc for fc in calls if fc.get("name") == "web_search"]
            for fc in calls:
                if fc.get("name") != "web_search":
                    client_calls.append({"name": fc.get("name"), "args": fc.get("args") or {}})
            if server_calls and not client_calls:
                searched = True
                contents.append({"role": "model", "parts": [{"functionCall": fc} for fc in server_calls]})
                resp_parts = []
                for fc in server_calls:
                    res = await web_search(str((fc.get("args") or {}).get("query", "")))
                    resp_parts.append({"functionResponse": {"name": "web_search", "response": {"result": res}}})
                contents.append({"role": "user", "parts": resp_parts})
                continue
            break
    return {"reply": reply, "tool_calls": client_calls, "searched": searched}
