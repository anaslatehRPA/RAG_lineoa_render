import os
import re
import argparse
import traceback
from typing import Dict, List, Tuple, Any

from dotenv import load_dotenv

# LlamaIndex + Gemini (ยังคงใช้เวอร์ชันเดิม; มี DeprecationWarning ได้ ใช้งานได้ปกติ)
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document, Settings
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.gemini import Gemini

from flask import Flask, request, jsonify

# ---------------- Base config ----------------
load_dotenv()

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
if not GEMINI_API_KEY:
    raise ValueError("ต้องตั้งค่า GOOGLE_API_KEY หรือ GEMINI_API_KEY")

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.0-flash").strip()
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-004").strip()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# โครงสร้างที่ต้องการ: app/data/<ProjectName>/*.md|*.txt
DATA_ROOT = os.getenv("DATA_ROOT", os.path.join(BASE_DIR, "data")).strip()

# LINE tokens (เปิด /callback อัตโนมัติเมื่อมี)
LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET", "").strip()

# ห้ามแสดงแหล่งที่มา (ดีฟอลต์ False)
REVEAL_SOURCES = str(os.getenv("REVEAL_SOURCES", "false")).lower() in ("1", "true", "yes", "y")

# โปรเจกต์ดีฟอลต์ (กรณีมีหลายโปรเจกต์และผู้ใช้ไม่ระบุ)
DEFAULT_PROJECT = os.getenv("DEFAULT_PROJECT", "").strip()

# ---------------- RAG runtime (multi-project under app/data) ----------------
projects_docs: Dict[str, List[Document]] = {}
project_indices: Dict[str, VectorStoreIndex] = {}
project_query_engines: Dict[str, Any] = {}

last_init_error = ""
current_default_project = DEFAULT_PROJECT  # สลับได้ระหว่างรันด้วย "ใช้ <project>"

def list_files(root: str) -> List[str]:
    out = []
    try:
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith((".md", ".txt")):
                    out.append(os.path.join(dirpath, fn))
    except Exception:
        pass
    return out

def discover_projects() -> List[str]:
    """
    มองหาโปรเจกต์เป็น 'โฟลเดอร์ย่อยใต้ DATA_ROOT' ที่มีไฟล์ .md/.txt (recursive)
    ตัวอย่าง:
      app/data/Project_Alpha/*.md
      app/data/Project_site_B/*.txt
    """
    projs = []
    if os.path.isdir(DATA_ROOT):
        for name in sorted(os.listdir(DATA_ROOT)):
            p = os.path.join(DATA_ROOT, name)
            if os.path.isdir(p) and list_files(p):
                projs.append(name)
    return projs

def load_docs_for_project(project: str) -> List[Document]:
    """โหลดเอกสารของโปรเจกต์เดียวจาก app/data/<project>"""
    try:
        root = os.path.join(DATA_ROOT, project)
        if not os.path.isdir(root):
            print(f"[Init] Project dir not found: {root}", flush=True)
            return []
        reader = SimpleDirectoryReader(root, recursive=True, filename_as_id=True, required_exts=[".md", ".txt"])
        docs = reader.load_data()
        print(f"[Init] [{project}] Loaded documents: {len(docs)} from {root}", flush=True)
        return docs
    except Exception as e:
        print(f"[Init] [{project}] Error loading documents:", e, flush=True)
        traceback.print_exc()
        return []

def build_index_for_project(project: str, docs: List[Document]):
    """สร้างดัชนีและ query engine ให้โปรเจกต์"""
    global last_init_error
    if not docs:
        project_indices.pop(project, None)
        project_query_engines.pop(project, None)
        print(f"[Init] [{project}] No documents -> query engine not ready", flush=True)
        return
    try:
        # ตั้งค่า LLM/Embedding หนึ่งครั้งเมื่อเริ่มต้น
        if not project_indices:
            Settings.embed_model = GeminiEmbedding(api_key=GEMINI_API_KEY, model_name=EMBED_MODEL)
            Settings.llm = Gemini(
                api_key=GEMINI_API_KEY,
                model=LLM_MODEL,
                system_instruction="""
ชื่อบอท: SitePilot
บทบาท: ผู้ช่วยวิเคราะห์ Project Planning/Scheduling/Cost Control โดยตอบจากข้อมูลภายใน (RAG) เท่านั้น
นโยบาย:
- ห้ามเปิดเผยชื่อไฟล์ เส้นทางไฟล์ หรือ URL ภายในองค์กรในคำตอบ
- ข้อมูลไม่พอให้ขอรายละเอียดเพิ่ม (โครงการ/ช่วงเวลา/ตัวชี้วัด) และหลีกเลี่ยงการเดา
สไตล์: กระชับ ใช้บูลเล็ตเมื่อสรุปผล/ขั้นตอน/ข้อค้นพบ
ตอบเป็นภาษาเดียวกับข้อความของผู้ใช้เสมอ
                """,
            )
        idx = VectorStoreIndex.from_documents(docs)
        qe = idx.as_query_engine(similarity_top_k=5)
        project_indices[project] = idx
        project_query_engines[project] = qe
        last_init_error = ""
        print(f"[Init] [{project}] Index built -> query engine ready", flush=True)
    except Exception as e:
        last_init_error = str(e)
        print(f"[Init] [{project}] Error building index:", e, flush=True)
        traceback.print_exc()
        project_indices.pop(project, None)
        project_query_engines.pop(project, None)

def ensure_all_indices_ready():
    """อุ่นเครื่องดัชนีทุกโปรเจกต์ใต้ app/data"""
    projs = discover_projects()
    if not projs:
        print(f"[Init] No project directories found under: {DATA_ROOT}", flush=True)
        return
    for p in projs:
        if p not in projects_docs:
            projects_docs[p] = load_docs_for_project(p)
        if p not in project_query_engines:
            build_index_for_project(p, projects_docs[p])

# ---------------- Sanitization: ห้ามเผย path/แหล่งที่มา ----------------
def sanitize_answer(text: str) -> str:
    if not text:
        return text or ""
    # ตัดบล็อค "แหล่งที่มา ...:" หรือ "Sources ...:" พร้อมรายการ
    text = re.sub(r"(?is)(?:^|\n)\s*แหล่งที่มา\s*\(.*?\)\s*:\s*(?:\n\s*[-•].*)+", "", text)
    text = re.sub(r"(?is)(?:^|\n)\s*Sources\s*\(.*?\)\s*:\s*(?:\n\s*[-•].*)+", "", text)
    # ลบบรรทัด bullet ที่เป็น path (Windows/Unix/UNC)
    text = re.sub(r"(?m)^\s*[-•]\s*[A-Za-z]:\\[^\r\n]+$", "", text)
    text = re.sub(r"(?m)^\s*[-•]\s*/[^\r\n]+$", "", text)
    text = re.sub(r"(?m)^\s*[-•]\s*\\\\[^\r\n]+$", "", text)
    # แทนที่ path อินไลน์
    text = re.sub(r"[A-Za-z]:\\[^\s\r\n]+", "[internal]", text)
    text = re.sub(r"\\\\[^\s\r\n]+", "[internal]", text)
    # ลบ double slash ที่ไม่ใช่ http/https (fixed-width lookbehind)
    text = re.sub(r"(?<!https:)(?<!http:)//[^\s\r\n]+", "", text)
    # เก็บรูปแบบบรรทัด
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text

# ---------------- Language + intents ----------------
def detect_lang(text: str, th_threshold: float = 0.3) -> str:
    thai_chars = re.findall(r"[\u0E00-\u0E7F]", text or "")
    if (len(thai_chars) / max(len(text or ""), 1)) > th_threshold:
        return "th"
    return "en"

GREETING_PATTERNS = [
    r"^\s*สวัสดี(ครับ|ค่ะ|คับ|ค่า)?\s*$",
    r"^\s*(หวัดดี|ทักทาย|ฮัลโหล)\s*$",
    r"^\s*(hello|hi|hey)\s*$",
]
HELP_PATTERNS = [r"^\s*(เมนู|help|วิธีใช้|เริ่มต้น|เริ่ม|howto|usage)\s*$"]
ACK_PATTERNS = [
    r"^\s*(ดีเลย|เยี่ยม|ยอดเยี่ยม|เจ๋ง|สุดยอด|โอเค|โอเคครับ|โอเคค่ะ|ok|okay|รับทราบ|เข้าใจแล้ว|ได้เลย|จัดไป)\s*\.?$",
    r"^\s*(ขอบคุณ|ขอบคุณครับ|ขอบคุณค่ะ|thanks?|thank you)\s*\.?$",
    r"^\s*(ครับ|ค่ะ|คับ|ค่า)\s*\.?$",
]
SWITCH_PATTERNS = [
    r"^\s*(ใช้|สลับไป|เปลี่ยนเป็น)\s+(.+?)\s*$",
    r"^\s*(switch\s+to|use)\s+(.+?)\s*$",
]

def is_match_any(text, patterns):
    t = text.strip().lower()
    return any(re.search(p, t, flags=re.IGNORECASE) for p in patterns)

def normalize_key(s: str) -> str:
    """ทำชื่อโปรเจกต์ให้เทียบได้แม่นยำ (ลบช่องว่าง/ขีด/อักขระไม่ใช่ a-z0-9)"""
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())

def try_extract_switch_project(text: str, projects: List[str]) -> str:
    t = text.strip()
    for p in SWITCH_PATTERNS:
        m = re.match(p, t, flags=re.IGNORECASE)
        if m:
            name = m.group(2).strip()
            target_norm = normalize_key(name)
            for pj in projects:
                if normalize_key(pj) == target_norm:
                    return pj
    return ""

def greeting_message(lang: str) -> str:
    if lang == "th":
        return "สวัสดี เราคือ SitePilot พร้อมช่วยจากข้อมูลภายในของคุณ ระบุโครงการ/ช่วงเวลา/หัวข้อที่ต้องการได้เลย"
    return "Hello! I'm SitePilot. I can help using your internal data. Tell me the project/timeframe/topic you need."

def menu_message(lang: str, projects: List[str]) -> str:
    if lang == "th":
        base = (
            "ตัวอย่างที่ถามได้:\n"
            "- สรุปความคืบหน้าของ [ชื่อโปรเจกต์] ณ เดือนล่าสุด\n"
            "- งานไหนล่าช้าและกระทบเส้นวิกฤติบ้าง\n"
            "- สรุป EV/AC/PV และ CPI/SPI พร้อมธงเตือน\n"
            "- Cash Flow เดือนล่าสุด เทียบแผนกับจริง\n"
            "- คำนวณ EAC/ETC/TCPI แบบย่อ\n"
            "- สลับโปรเจกต์: ใช้ Project_site_B"
        )
        if projects:
            base += f"\n\nโปรเจกต์ที่มี: {', '.join(projects)}"
        return base
    base = (
        "You can ask:\n"
        "- Overall progress for [project] in the latest month\n"
        "- Which activities are delayed and on the critical path\n"
        "- EV/AC/PV with CPI/SPI and flags\n"
        "- Latest month cash flow plan vs actual\n"
        "- Quick EAC/ETC/TCPI\n"
        "- Switch project: switch to Project_site_B"
    )
    if projects:
        base += f"\n\nAvailable projects: {', '.join(projects)}"
    return base

def ack_message(lang: str) -> str:
    return "รับทราบครับ" if lang == "th" else "Got it!"

def yw_message(lang: str) -> str:
    return "ยินดีครับ" if lang == "th" else "You're welcome."

def build_lang_prompt_prefix(lang: str) -> str:
    if lang == "th":
        return (
            "ตอบเป็นภาษาไทยเท่านั้น กระชับ ใช้บูลเล็ตเมื่อสรุปผล/ขั้นตอน/ข้อค้นพบ "
            "ห้ามเปิดเผยชื่อไฟล์หรือเส้นทางไฟล์หรือ URL ภายในองค์กร "
            "ถ้าข้อมูลไม่พอให้ขอรายละเอียดเพิ่มเท่านั้น\n\n"
        )
    return (
        "Answer in English only. Be concise. Use bullets for summaries/findings. "
        "Do NOT reveal internal filenames, file paths, or internal URLs. "
        "If information is insufficient, ask for details only.\n\n"
    )

def choose_project_from_message(message: str, projects: List[str]) -> Tuple[str, bool]:
    """
    พยายามเดาโปรเจกต์จากข้อความ (normalize ชื่อเพื่อรองรับช่องว่าง/underscore/case)
    คืนค่า (project_name, is_confident)
    """
    msg_norm = normalize_key(message)
    candidates = [p for p in projects if normalize_key(p) in msg_norm]
    if len(candidates) == 1:
        return candidates[0], True
    elif len(candidates) > 1:
        return "", False
    return "", False

def handle_user_message(message: str) -> str:
    global current_default_project

    lang = detect_lang(message)

    # เตรียมดัชนีให้พร้อม
    ensure_all_indices_ready()
    projs = list(project_query_engines.keys())

    # Intent: switch project
    sp = try_extract_switch_project(message, projs)
    if sp:
        current_default_project = sp
        return ("สลับไปใช้โปรเจกต์: " + sp) if lang == "th" else ("Switched to project: " + sp)

    # Intent shortcuts (no RAG)
    if is_match_any(message, GREETING_PATTERNS):
        return greeting_message(lang)
    if is_match_any(message, HELP_PATTERNS):
        return menu_message(lang, projs)
    if is_match_any(message, ACK_PATTERNS):
        if re.search(r"(ขอบคุณ|thanks?|thank you)", message, flags=re.IGNORECASE):
            return yw_message(lang)
        return ack_message(lang)

    if not projs:
        ans = "ยังไม่พบข้อมูลโปรเจกต์ในโฟลเดอร์ app/data" if lang == "th" \
              else "No project data found under app/data."
        return sanitize_answer(ans)

    # เลือกโปรเจกต์
    project, _ = choose_project_from_message(message, projs)
    if not project:
        if current_default_project:
            project = current_default_project
        elif len(projs) == 1:
            project = projs[0]
        else:
            if lang == "th":
                return sanitize_answer(f"พบหลายโปรเจกต์: {', '.join(projs)} โปรดระบุชื่อโปรเจกต์ในคำถาม หรือพิมพ์ 'ใช้ <ชื่อโปรเจกต์>'")
            return sanitize_answer(f"Multiple projects detected: {', '.join(projs)}. Please mention a project or type 'switch to <project>'.")

    # RAG query กับโปรเจกต์ที่เลือก
    qe = project_query_engines.get(project)
    if not qe:
        if lang == "th":
            return sanitize_answer(f"โปรเจกต์ '{project}' ยังไม่พร้อมใช้งาน (ยังสร้างดัชนีไม่สำเร็จ) กรุณาลองใหม่")
        return sanitize_answer(f"Project '{project}' is not ready (index not built). Please try again.")

    prefix = build_lang_prompt_prefix(lang)
    proj_note = f"(โปรเจกต์: {project})\n" if lang == "th" else f"(project: {project})\n"
    prompt1 = f"{prefix}{proj_note}" + ("คำถาม:\n" if lang == "th" else "Question:\n") + message
    response1 = qe.query(prompt1)
    ans1 = str(response1 or "").strip()

    # ตรวจภาษา ถ้าผิด ลองอีกรอบ
    def is_thai(text: str, threshold: float = 0.3) -> bool:
        th = re.findall(r"[\u0E00-\u0E7F]", text or "")
        return (len(th) / max(len(text or ""), 1)) > threshold
    mismatch = (lang == "th" and not is_thai(ans1)) or (lang == "en" and is_thai(ans1))
    if mismatch:
        strict_prefix = ("ตอบเป็นภาษาไทยเท่านั้น (ห้ามผสมภาษา) ห้ามเปิดเผยชื่อไฟล์/เส้นทางไฟล์/URL ภายใน\n\n") if lang == "th" \
                        else ("Answer strictly in English only (no mixed language). Do NOT reveal internal filenames/paths/URLs.\n\n")
        prompt2 = f"{strict_prefix}{proj_note}" + ("คำถาม:\n" if lang == "th" else "Question:\n") + message
        response2 = qe.query(prompt2)
        ans = str(response2 or "").strip()
    else:
        ans = ans1

    if not ans:
        ans = "ไม่พบบันทึกที่ตรงกับคำถาม โปรดระบุช่วงเวลา/หัวข้อให้ชัดเจนขึ้น" if lang == "th" \
              else "No matching records found. Please specify timeframe/topic more clearly."

    return sanitize_answer(ans)

def chunk_text(text: str, limit: int = 1800) -> List[str]:
    chunks, cur, cur_len = [], [], 0
    for line in (text or "").splitlines(True):
        if cur_len + len(line) > limit:
            chunks.append("".join(cur)); cur = [line]; cur_len = len(line)
        else:
            cur.append(line); cur_len += len(line)
    if cur: chunks.append("".join(cur))
    return chunks

# ---------------- CLI mode ----------------
def run_cli():
    print("SitePilot CLI — โครงสร้าง app/data/<Project>/ ... (exit เพื่อออก, status เพื่อตรวจสถานะ, เมนู/Help ดูตัวอย่าง)\n")
    ensure_all_indices_ready()
    projs = list(project_query_engines.keys())
    print({
        "DATA_ROOT": DATA_ROOT,
        "projects": projs,
        "docs": {p: len(projects_docs.get(p, [])) for p in projs},
        "ready_projects": [p for p in projs if p in project_query_engines],
        "last_init_error": last_init_error,
        "current_default_project": current_default_project or "(none)",
    })
    print()
    while True:
        try:
            msg = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nจบการทำงาน")
            break
        if not msg:
            continue
        lower = msg.lower()
        if lower in ["exit", "quit", "q"]:
            print("จบการทำงาน")
            break
        if lower == "status":
            projs2 = list(project_query_engines.keys())
            print({
                "DATA_ROOT": DATA_ROOT,
                "projects": projs2,
                "docs": {p: len(projects_docs.get(p, [])) for p in projs2},
                "ready": {p: (p in project_query_engines) for p in projs2},
                "last_init_error": last_init_error,
                "current_default_project": current_default_project or "(none)",
            })
            continue
        print(handle_user_message(msg))
        print()

# ---------------- Webhook mode (generic + LINE OA) ----------------
def run_webhook(port: int):
    app = Flask(__name__)

    # PREWARM
    ensure_all_indices_ready()

    @app.get("/status")
    def status():
        projs = list(project_query_engines.keys())
        return {
            "DATA_ROOT": DATA_ROOT,
            "projects": projs,
            "docs": {p: len(projects_docs.get(p, [])) for p in projs},
            "ready": {p: (p in project_query_engines) for p in projs},
            "gemini_key_present": bool(GEMINI_API_KEY),
            "line_enabled": bool(LINE_CHANNEL_ACCESS_TOKEN and LINE_CHANNEL_SECRET),
            "reveal_sources": REVEAL_SOURCES,
            "current_default_project": current_default_project or "(none)",
            "last_init_error": last_init_error,
        }, 200

    @app.post("/webhook")
    def webhook():
        try:
            data = request.get_json(silent=True) or {}
            message = str(data.get("message", "")).strip()
            if not message:
                return jsonify({"error": "missing 'message'"}), 400
            ans = handle_user_message(message)
            return jsonify({"answer": ans, "projects": list(project_query_engines.keys())})
        except Exception as e:
            print("webhook error:", e, flush=True)
            traceback.print_exc()
            return jsonify({"error": "internal error"}), 500

    # LINE OA webhook (เปิดอัตโนมัติเมื่อมี token)
    if LINE_CHANNEL_ACCESS_TOKEN and LINE_CHANNEL_SECRET:
        try:
            from linebot.v3.messaging import MessagingApi, Configuration, ApiClient
            from linebot.v3.messaging.models import TextMessage, ReplyMessageRequest
            from linebot.v3.webhook import WebhookHandler
            from linebot.v3.webhooks import MessageEvent, TextMessageContent
            from linebot.v3.exceptions import InvalidSignatureError
        except Exception as e:
            print("[LINE] line-bot-sdk not installed. `pip install line-bot-sdk`", flush=True)
            print("Error:", e, flush=True)
            MessagingApi = None

        if MessagingApi is not None:
            configuration = Configuration(access_token=LINE_CHANNEL_ACCESS_TOKEN)
            api_client = ApiClient(configuration)
            line_bot_api = MessagingApi(api_client)
            handler = WebhookHandler(channel_secret=LINE_CHANNEL_SECRET)

            @app.post("/callback")
            def callback():
                signature = request.headers.get("X-Line-Signature", "")
                body = request.get_data(as_text=True)
                try:
                    handler.handle(body, signature)
                except InvalidSignatureError:
                    return "Invalid signature", 400
                except Exception as e:
                    print("LINE Webhook error:", e, flush=True)
                    traceback.print_exc()
                    return "Error", 200
                return "OK", 200

            @handler.add(MessageEvent, message=TextMessageContent)
            def line_event_handler(event: MessageEvent):
                try:
                    user_message = getattr(event.message, "text", "").strip()
                    answer = handle_user_message(user_message)
                    answer = sanitize_answer(answer)
                    parts = chunk_text(answer)
                    line_bot_api.reply_message(
                        ReplyMessageRequest(
                            reply_token=event.reply_token,
                            messages=[TextMessage(text=p) for p in parts[:5]],
                        )
                    )
                except Exception as e:
                    print("LINE Handler error:", e, flush=True)
                    traceback.print_exc()

            print("[LINE] LINE webhook ENABLED at /callback", flush=True)
        else:
            print("[LINE] LINE SDK unavailable -> /callback not registered", flush=True)
    else:
        print("[LINE] Tokens not found -> /callback disabled", flush=True)

    print(f"Running webhook on http://0.0.0.0:{port}")
    print("POST /webhook with JSON {\"message\":\"คำถาม\"}")
    app.run(host="0.0.0.0", port=port, debug=True)

# ---------------- Entry ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SitePilot — CLI หรือ Webhook")
    parser.add_argument("--mode", choices=["cli", "webhook"], default="cli", help="โหมดการทำงาน (ค่าเริ่มต้น: cli)")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "5000")), help="พอร์ตสำหรับโหมด webhook")
    args = parser.parse_args()

    if args.mode == "cli":
        run_cli()
    else:
        run_webhook(args.port)