import io
import json
import os
import secrets
import sqlite3
import tempfile
import traceback
from datetime import datetime
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, StreamingResponse
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from pydantic import BaseModel
from yandex_ai_studio_sdk import AIStudio

load_dotenv()

app = FastAPI()

API_KEY = os.getenv("YC_API_KEY")
FOLDER_ID = os.getenv("YC_FOLDER_ID")
DB_PATH = "a3vonok.db"

if not API_KEY or not FOLDER_ID:
    raise RuntimeError("Не найдены YC_API_KEY или YC_FOLDER_ID в файле .env!")

sdk = AIStudio(auth=API_KEY, folder_id=FOLDER_ID)
ACTIVE_SESSIONS: dict[str, dict] = {}


def load_users() -> dict:
    raw = os.getenv("APP_USERS", "admin:admin:admin")
    users = {}
    for entry in raw.split(","):
        parts = [p.strip() for p in entry.strip().split(":")]
        if len(parts) >= 2:
            it = iter(parts)
            login = next(it)
            password = next(it)
            role = next(it, "agent")
            users[login] = {"password": password, "role": role}
    return users


@app.post("/api/login")
async def login(request: Request):
    body = await request.json()
    username = str(body.get("username", "")).strip()
    password = str(body.get("password", "")).strip()

    users = load_users()
    user_info = users.get(username)

    is_valid_user = user_info is not None
    is_valid_pass = is_valid_user and secrets.compare_digest(
        password.encode("utf-8"),
        user_info["password"].encode("utf-8"),
    )

    if not (is_valid_user and is_valid_pass):
        raise HTTPException(status_code=401, detail="Неверный логин или пароль")

    token = secrets.token_hex(24)
    user_data = {"username": username, "role": user_info["role"]}
    ACTIVE_SESSIONS[token] = user_data
    return {"token": token, "user": user_data}


def get_current_user(
    x_auth_token: str | None = Header(default=None),
    token: str | None = None,
) -> dict:
    tok = x_auth_token or token
    if not tok or tok not in ACTIVE_SESSIONS:
        raise HTTPException(status_code=401, detail="Требуется авторизация")
    return ACTIVE_SESSIONS[tok]


def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Недостаточно прав")
    return user
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS app_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                data TEXT NOT NULL
            )
        """)
        conn.commit()


init_db()


class QuestionAssessment(BaseModel):
    question_id: str
    score: int | None
    reason: str


class A3vonokEvaluation(BaseModel):
    agent_tag: str
    summary: str
    items: list[QuestionAssessment]


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/me")
async def get_me(user: dict = Depends(get_current_user)):
    return user


@app.get("/api/state")
async def get_state(user: dict = Depends(get_current_user)):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT data FROM app_state WHERE id = 1").fetchone()
        if row:
            return json.loads(next(iter(row)))
        return None


@app.post("/api/state")
async def save_state(request: Request, user: dict = Depends(require_admin)):
    body = await request.json()
    raw_json = json.dumps(body, ensure_ascii=False)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO app_state (id, data) VALUES (1, ?) "
            "ON CONFLICT(id) DO UPDATE SET data = excluded.data",
            (raw_json,),
        )
        conn.commit()
    return {"status": "ok"}


@app.post("/api/analyze-call")
async def analyze_call(
    audio: UploadFile = File(...),
    template_json: str = Form(...),
    user: dict = Depends(require_admin),
):
    if not audio.filename:
        raise HTTPException(status_code=400, detail="Файл не выбран.")

    ext = audio.filename.rsplit(".", 1)[-1].lower() if "." in audio.filename else ""
    if ext == "ogg":
        audio_format = "ogg_opus"
    elif ext in ["mp3", "wav"]:
        audio_format = ext
    else:
        raise HTTPException(
            status_code=400,
            detail="Неподдерживаемый формат. Загрузите MP3, WAV или OGG.",
        )

    try:
        template = json.loads(template_json)
    except Exception:
        raise HTTPException(status_code=400, detail="Некорректный формат шаблона чек-листа.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
        tmp.write(await audio.read())
        tmp_path = tmp.name

    try:
        with open(tmp_path, "rb") as f:
            audio_bytes = f.read()

        stt = sdk.speechkit.speech_to_text(
            audio_format=audio_format,
            model="general",
            language_codes="ru-RU",
            text_normalization=sdk.speechkit.speech_to_text.TextNormalization(
                literature_text=True
            ),
            speaker_labeling=True,
        )

        operation = stt.run_deferred(audio_bytes)
        stt_result = operation.wait()

        raw_utterances = []
        for channel in stt_result:
            speaker_tag = str(channel.tag)
            for utt in channel.utterances:
                start_ms = utt.timespan.start_time_ms
                start_sec = int(start_ms // 1000)
                mins, secs = divmod(start_sec, 60)

                raw_utterances.append({
                    "tag": speaker_tag,
                    "time": f"{mins:02d}:{secs:02d}",
                    "start_ms": start_ms,
                    "text": utt.text,
                })

        raw_utterances.sort(key=lambda x: x["start_ms"])

        if not raw_utterances:
            raise HTTPException(
                status_code=400, detail="Не удалось распознать речь в аудиофайле."
            )

        raw_dialogue_text = "\n".join(
            [f"[{u['time']}] Спикер {u['tag']}: {u['text']}" for u in raw_utterances]
        )

        criteria_lines = []
        for sec in template.get("sections", []):
            criteria_lines.append(f"Раздел «{sec.get('name')}»:")
            for q in sec.get("items", []):
                crit_mark = " [КРИТИЧЕСКИЙ КРИТЕРИЙ]" if q.get("critical") else ""
                criteria_lines.append(
                    f"- ID: '{q.get('id')}' | Критерий: «{q.get('name')}» | "
                    f"Шкала баллов: целое число от 0 до {q.get('max')}{crit_mark}"
                )

        criteria_prompt_block = "\n".join(criteria_lines)

        model = sdk.models.completions("yandexgpt", model_version="rc")
        model = model.configure(temperature=0.2, response_format=A3vonokEvaluation)

        system_prompt = (
            "Ты — руководитель отдела контроля качества звонков. "
            "Перед тобой расшифровка телефонного разговора с метками 'Спикер 0' и 'Спикер 1'.\n"
            "Задача 1: Определи по смыслу фраз, кто из них является ОПЕРАТОРОМ (сотрудником компании), "
            "а кто КЛИЕНТОМ. Верни в поле agent_tag значение '0' или '1' (номер спикера-оператора).\n"
            "Задача 2: Оцени работу оператора строго по переданному чек-листу.\n\n"
            f"ЧЕК-ЛИСТ ({template.get('name')}):\n{criteria_prompt_block}\n\n"
            "Правила оценки:\n"
            "1. Для КАЖДОГО критерия верни его точный question_id, целое число score "
            "в пределах от 0 до указанного максимума (или null, если критерий абсолютно не применим к ситуации звонка) "
            "и краткое обоснование (reason) в 1 предложение.\n"
            "2. В поле summary напиши общее резюме звонка в 2-3 предложениях (что сделано хорошо, что улучшить)."
        )

        gpt_result = model.run([
            {"role": "system", "text": system_prompt},
            {"role": "user", "text": f"Расшифровка диалога:\n{raw_dialogue_text}"},
        ])

        raw_json_text = next(iter(gpt_result.alternatives)).text
        evaluation_data = json.loads(raw_json_text)

        detected_agent_tag = str(evaluation_data.get("agent_tag", "0")).strip()
        final_utterances = []
        for u in raw_utterances:
            is_agent = u["tag"] == detected_agent_tag
            final_utterances.append({
                "role": "Оператор" if is_agent else "Клиент",
                "time": u["time"],
                "start_ms": u["start_ms"],
                "text": u["text"],
                "isAgent": is_agent,
            })

        return {
            "transcript": final_utterances,
            "evaluation": evaluation_data,
        }

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/api/export-excel")
async def export_excel(user: dict = Depends(get_current_user)):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT data FROM app_state WHERE id = 1").fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="База данных пока пуста.")

    data = json.loads(next(iter(row)))
    evaluations = data.get("evaluations", [])

    if not evaluations:
        raise HTTPException(status_code=400, detail="Нет сохранённых оценок для выгрузки.")

    wb = Workbook()
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1874D1", end_color="1874D1", fill_type="solid")

    def style_header(ws):
        for cell in next(ws.iter_rows(max_row=1)):
            cell.font = header_font
            cell.fill = header_fill

    ws_log = wb.active
    ws_log.title = "Журнал проверок"
    ws_log.append([
        "Дата звонка",
        "Сотрудник",
        "Отдел",
        "Чек-лист",
        "Итоговая оценка (%)",
        "Крит. ошибка",
        "Звонок / Файл",
        "Резюме и комментарий",
    ])
    style_header(ws_log)

    emp_stats = {}

    for ev in evaluations:
        score = round(float(ev.get("score", 0)), 1)
        is_crit = bool(ev.get("critical", False))
        emp = ev.get("employee", "Не указан")

        ws_log.append([
            ev.get("date", ""),
            emp,
            ev.get("department", ""),
            ev.get("templateName", ""),
            score,
            "Да" if is_crit else "Нет",
            ev.get("call", ""),
            ev.get("comment", ""),
        ])

        if emp not in emp_stats:
            emp_stats[emp] = {"count": 0, "sum_score": 0.0, "crit": 0}
        emp_stats[emp]["count"] += 1
        emp_stats[emp]["sum_score"] += score
        if is_crit:
            emp_stats[emp]["crit"] += 1

    ws_det = wb.create_sheet(title="Детализация по критериям")
    ws_det.append([
        "Дата звонка",
        "Сотрудник",
        "Чек-лист",
        "Раздел",
        "Критерий",
        "Балл",
        "Макс. балл",
        "Мнение ИИ / Обоснование",
    ])
    style_header(ws_det)

    for ev in evaluations:
        tpl = ev.get("templateSnapshot", {})
        answers = ev.get("answers", {})
        reasons = ev.get("aiReasons", {})

        for sec in tpl.get("sections", []):
            for q in sec.get("items", []):
                qid = q.get("id")
                ans = answers.get(qid)
                ws_det.append([
                    ev.get("date", ""),
                    ev.get("employee", ""),
                    ev.get("templateName", ""),
                    sec.get("name", ""),
                    q.get("name", ""),
                    "Не применимо" if ans is None else ans,
                    q.get("max", ""),
                    reasons.get(qid, ""),
                ])

    ws_rep = wb.create_sheet(title="Сводка по сотрудникам")
    ws_rep.append([
        "Сотрудник",
        "Проверено звонков",
        "Средний балл (%)",
        "Критических ошибок",
    ])
    style_header(ws_rep)

    for emp, st in sorted(emp_stats.items()):
        avg = round(st["sum_score"] / st["count"], 1) if st["count"] else 0
        ws_rep.append([emp, st["count"], avg, st["crit"]])

    for ws in wb.worksheets:
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col)
            col_letter = next(iter(col)).column_letter
            ws.column_dimensions[col_letter].width = min(max_len + 4, 55)

    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)

    filename = f"A3vonok_Report_{datetime.now().strftime('%Y-%m-%d')}.xlsx"
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
