import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from mem0 import Memory

SANDBOX_ROOT = Path(os.getenv("MERGUN_SANDBOX_DIR", "./mergun_sandbox")).resolve()
SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)

MEMORY_LOG_FILE = Path(os.getenv("MERGUN_MEMORY_LOG", "./mergun_memory_fallback.jsonl")).resolve()
TRAINING_DATA_FILE = Path(os.getenv("MERGUN_TRAINING_FILE", "./mergun_training_data.jsonl")).resolve()

ALLOWED_EXTS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".json",
    ".yaml", ".yml", ".md", ".txt", ".html", ".css", ".sql", ".sh"
}

BLOCKED_PATTERNS = [
    r"\brm\s+-rf\b",
    r"\bsudo\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
]


class MergunMemoryStore:
    def __init__(self) -> None:
        self._mem: Memory | None = None
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                config = {
                    "vector_store": {
                        "provider": "qdrant",
                        "config": {
                            "host": os.getenv("QDRANT_HOST", "127.0.0.1"),
                            "port": int(os.getenv("QDRANT_PORT", "6333")),
                        },
                    },
                    "llm": {
                        "provider": "openai",
                        "config": {
                            "model": os.getenv("MERGUN_MEMORY_MODEL", "gpt-4o-mini"),
                            "api_key": api_key,
                        },
                    },
                }
                self._mem = Memory.from_config(config)
            except Exception:
                self._mem = None

    def recall(self, user_id: str, query: str, limit: int = 5) -> str:
        if self._mem is not None:
            try:
                res = self._mem.search(query=query, user_id=user_id, limit=limit)
                items = res.get("results", []) if isinstance(res, dict) else res
                lines = [f"- {it.get('memory', '').strip()}" for it in (items or []) if it.get("memory")]
                if lines:
                    return "\n".join(lines)
            except Exception:
                pass

        if not MEMORY_LOG_FILE.exists():
            return ""
        matched = []
        with MEMORY_LOG_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if row.get("user_id") == user_id:
                        matched.append(f"- Хэрэглэгч: {row.get('user_msg')} | Мэргүн: {row.get('assistant_msg')}")
                except Exception:
                    continue
        return "\n".join(matched[-limit:])

    def remember(self, user_id: str, user_msg: str, assistant_msg: str) -> None:
        if self._mem is not None:
            try:
                self._mem.add(
                    [
                        {"role": "user", "content": user_msg},
                        {"role": "assistant", "content": assistant_msg},
                    ],
                    user_id=user_id,
                )
                return
            except Exception:
                pass

        MEMORY_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "user_id": user_id,
            "user_msg": user_msg,
            "assistant_msg": assistant_msg,
        }
        with MEMORY_LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _llm(model_env: str, default_model: str, temp: float) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv(model_env, default_model),
        temperature=temp,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


class ChatState(TypedDict):
    user_id: str
    message: str
    memory_ctx: str
    reply: str
    critique: str
    approved: bool
    turns: int


def _draft_node(state: ChatState) -> ChatState:
    llm = _llm("MERGUN_CHAT_MODEL", "gpt-4o-mini", 0.3)
    sys_msg = (
        "Чи бол Мэргүн AI. Монгол хэл дээр тодорхой, үнэн зөв, практик хариулт өг.\n"
        f"Санах ойн мэдээлэл:\n{state.get('memory_ctx') or 'Байхгүй'}\n"
        f"Засварлах заавар:\n{state.get('critique') or 'Байхгүй'}"
    )
    out = llm.invoke([
        SystemMessage(content=sys_msg),
        HumanMessage(content=state["message"]),
    ]).content
    return {"reply": out, "turns": state.get("turns", 0) + 1}


def _judge_node(state: ChatState) -> ChatState:
    if len(state["message"].strip()) < 25 and state.get("turns", 0) >= 1:
        return {"approved": True, "critique": ""}

    llm = _llm("MERGUN_JUDGE_MODEL", "gpt-4o-mini", 0.1)
    verdict = llm.invoke([
        HumanMessage(
            content=(
                "Дараах хариултыг шалга. Бодит/логик алдаа эсвэл чухал зүйл дутуу бол эхний мөрөнд 'FIX', "
                "зөв бол 'OK' гэж бичээд доор нь товч тайлбар бич.\n\n"
                f"Асуулт: {state['message']}\nХариулт: {state['reply']}"
            )
        )
    ]).content.strip()

    first = verdict.splitlines()[0].strip().upper() if verdict else ""
    if first == "OK":
        return {"approved": True, "critique": ""}
    return {"approved": False, "critique": verdict}


def _route_chat(state: ChatState) -> str:
    return "done" if state.get("approved") or state.get("turns", 0) >= 2 else "fix"


def build_self_improving_chat():
    g = StateGraph(ChatState)
    g.add_node("draft", _draft_node)
    g.add_node("judge", _judge_node)
    g.set_entry_point("draft")
    g.add_edge("draft", "judge")
    g.add_conditional_edges("judge", _route_chat, {"fix": "draft", "done": END})
    return g.compile()


def _safe_sandbox_path(rel_path: str) -> Path:
    clean = rel_path.lstrip("/").strip()
    target = (SANDBOX_ROOT / clean).resolve()
    if target != SANDBOX_ROOT and SANDBOX_ROOT not in target.parents:
        raise ValueError(f"Хориотой зам: {rel_path}")
    return target


def _run_code_check(cmd: str) -> tuple[bool, str]:
    c = cmd.strip()
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, c):
            return False, f"Хориглосон команд: {c}"
    if not c.startswith(("python3 -m py_compile ", "python -m py_compile ", "pytest", "python3 -m unittest", "python -m unittest")):
        c = f"python -m py_compile {c}"
    try:
        proc = subprocess.run(c, shell=True, cwd=str(SANDBOX_ROOT), capture_output=True, text=True, timeout=25)
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out or "OK"
    except subprocess.TimeoutExpired:
        return False, "Шалгалт хугацаа хэтэрлээ."


class CoderState(TypedDict):
    task: str
    target_file: str
    code: str
    check_cmd: str
    passed: bool
    log: str
    attempt: int
    max_attempts: int
    summary: str


def _write_node(state: CoderState) -> CoderState:
    existing = ""
    if state.get("target_file"):
        p = _safe_sandbox_path(state["target_file"])
        if p.exists():
            existing = p.read_text(encoding="utf-8")

    prompt = (
        "Чи бол Мэргүн өөрөө код бичиж, засварладаг модуль. Доорх форматыг ЯГ баримтал:\n\n"
        "FILE: <файлын нэр, жишээ нь helper.py>\n"
        "CHECK: <шалгах команд, жишээ нь python -m py_compile helper.py>\n"
        "CODE:\n"
        "```python\n"
        "# Бүрэн код\n"
        "```\n"
        "SUMMARY:\n"
        "<Товч тайлбар>\n\n"
        f"Зорилтот файл: {state.get('target_file') or 'auto_module.py'}\n"
        f"Одоогийн код:\n{existing or '(Хоосон)'}\n\n"
        f"Өмнөх шалгалт амжилттай юу: {state.get('passed')}\n"
        f"Өмнөх лог:\n{state.get('log') or 'Байхгүй'}\n\n"
        f"Даалгавар: {state['task']}"
    )

    raw = _llm("MERGUN_CODER_MODEL", "gpt-4o", 0.2).invoke([
        SystemMessage(content="Зөвхөн цэвэр, ажиллах код бич. Нууц түлхүүр код дотор бүү бич."),
        HumanMessage(content=prompt),
    ]).content

    fm = re.search(r"^FILE:\s*(.+)$", raw, re.MULTILINE)
    cm = re.search(r"^CHECK:\s*(.+)$", raw, re.MULTILINE)
    codm = re.search(r"CODE:\s*\n```[a-zA-Z0-9_-]*\n(.*?)```", raw, re.DOTALL)
    sm = re.search(r"SUMMARY:\s*\n(.+)$", raw, re.DOTALL)

    rel_file = (fm.group(1).strip() if fm else state.get("target_file") or "auto_module.py")
    check_cmd = (cm.group(1).strip() if cm else f"python -m py_compile {rel_file}")
    code_str = codm.group(1) if codm else ""
    summary_str = sm.group(1).strip() if sm else "Код шинэчлэгдлээ."

    if code_str.strip():
        target = _safe_sandbox_path(rel_file)
        if target.suffix.lower() not in ALLOWED_EXTS:
            raise ValueError(f"Зөвшөөрөгдөөгүй өргөтгөл: {target.suffix}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code_str, encoding="utf-8")
        rel_file = str(target.relative_to(SANDBOX_ROOT))

    return {
        "target_file": rel_file,
        "code": code_str,
        "check_cmd": check_cmd,
        "summary": summary_str,
        "attempt": state.get("attempt", 0) + 1,
    }


def _verify_node(state: CoderState) -> CoderState:
    ok, log = _run_code_check(state["check_cmd"])
    return {"passed": ok, "log": log}


def _route_coder(state: CoderState) -> str:
    if state.get("passed") or state.get("attempt", 0) >= state.get("max_attempts", 3):
        return "end"
    return "retry"


def build_self_coder():
    g = StateGraph(CoderState)
    g.add_node("write", _write_node)
    g.add_node("verify", _verify_node)
    g.set_entry_point("write")
    g.add_edge("write", "verify")
    g.add_conditional_edges("verify", _route_coder, {"retry": "write", "end": END})
    return g.compile()


_store = MergunMemoryStore()
_chat_app = build_self_improving_chat()
_coder_app = build_self_coder()


def mergun_respond(user_id: str, message: str) -> str:
    ctx = _store.recall(user_id=user_id, query=message)
    out = _chat_app.invoke({
        "user_id": user_id,
        "message": message,
        "memory_ctx": ctx,
        "reply": "",
        "critique": "",
        "approved": False,
        "turns": 0,
    })
    reply = out["reply"]
    if not out.get("approved"):
        return "Дахин шалгах шаардлагатай. (Needs further review.)\n" + reply
    _store.remember(user_id=user_id, user_msg=message, assistant_msg=reply)
    return reply


def mergun_build_code(task: str, target_file: str = "", max_attempts: int = 3) -> dict:
    out = _coder_app.invoke({
        "task": task,
        "target_file": target_file,
        "code": "",
        "check_cmd": "",
        "passed": False,
        "log": "",
        "attempt": 0,
        "max_attempts": max_attempts,
        "summary": "",
    })
    _store.remember(
        user_id="system_coder",
        user_msg=f"Код бичих даалгавар: {task} ({out['target_file']})",
        assistant_msg=f"Амжилттай: {out['passed']} | {out['summary']}",
    )
    return {
        "file": out["target_file"],
        "passed": out["passed"],
        "attempts": out["attempt"],
        "log": out["log"],
        "summary": out["summary"],
        "code": out["code"],
    }


def mergun_save_feedback(user_id: str, question: str, model_answer: str, target_answer: str, rating: int) -> None:
    TRAINING_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "question": question,
        "model_answer": model_answer,
        "target_answer": target_answer,
        "rating": rating,
    }
    with TRAINING_DATA_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if target_answer.strip():
        _store.remember(user_id=user_id, user_msg=question, assistant_msg=target_answer)
