import sqlite3
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from mergun_core import mergun_respond, mergun_build_code

app = FastAPI(title="Mergun AI Core API", version="0.1.0")


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    session_id: str | None = Field(default="default")
    user_id: str | None = Field(default="default_user")


class CodeRequest(BaseModel):
    instruction: str = Field(..., min_length=1)
    filename: str | None = Field(default=None)


@app.get("/health")
def health():
    return {"status": "ok", "router_ready": True, "sandbox_dir": os.getenv("MERGUN_SANDBOX_DIR", "default")}


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        try:
            result = mergun_respond(
                message=req.prompt,
                session_id=req.session_id,
                user_id=req.user_id,
            )
        except TypeError:
            try:
                result = mergun_respond(message=req.prompt, user_id=req.user_id)
            except TypeError:
                result = mergun_respond(message=req.prompt)
        return {"ok": True, "data": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/build-code")
def build_code(req: CodeRequest):
    try:
        if req.filename:
            try:
                result = mergun_build_code(req.instruction, filename=req.filename)
            except TypeError:
                result = mergun_build_code(req.instruction)
        else:
            result = mergun_build_code(req.instruction)
        return {"ok": True, "data": result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


from self_improver import GuardrailedSelfImprover

_improver = GuardrailedSelfImprover(base_dir=r"C:\Users\B\mergun-ai")


class ImproveProposalRequest(BaseModel):
    target_file: str = "api.py"
    goal: str = "Improve stability, UTF-8 handling, and error clarity"


@app.post("/improve-proposal")
def improve_proposal(req: ImproveProposalRequest):
    try:
        return _improver.propose_improvement(target_file=req.target_file, goal=req.goal)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from translator_helper import (
    audit_translation, build_translation_prompt, correct_once, translate_long_text,
    memory_key, memory_lookup, memory_store, memory_stats,
)


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, pattern=r"\S")
    target_lang: str = Field(default="mn", pattern=r"\S")
    model: str = Field(default="gpt-4o-mini", pattern=r"\S")
    prompt_only: bool = False
    audit: bool = False
    use_memory: bool = Field(False, description="Audit and reuse passing translations locally.")
    auto_correct: bool = Field(False, description="Audit and attempt one correction if needed.")


class UTF8JSONResponse(JSONResponse):
    # Windows PowerShell 5.1 needs an explicit charset for JSON responses.
    media_type = "application/json; charset=utf-8"


@app.post("/translate", response_class=UTF8JSONResponse)
def translate(req: TranslateRequest):
    if req.prompt_only:
        return {"ok": True, "prompt": build_translation_prompt(req.text, target_lang=req.target_lang)}
    key = None
    if req.use_memory:
        try:
            key = memory_key(req.text, req.target_lang, req.model, req.auto_correct)
            cached = memory_lookup(key)
            if cached is not None:
                return cached
        except (sqlite3.Error, OSError, ValueError):
            key = None
    try:
        result = translate_long_text(req.text, model=req.model, target_lang=req.target_lang)
    except (RuntimeError, OSError, KeyError, IndexError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Translation service unavailable") from exc
    response = {"ok": True, "translation": result}
    if req.auto_correct:
        response.update(correct_once(req.text, result, req.target_lang, req.model))
    elif req.audit or req.use_memory:
        response["audit"] = audit_translation(req.text, result, req.target_lang, req.model)
    if req.use_memory:
        status = "unavailable"
        if key is not None:
            try:
                if key == memory_key(req.text, req.target_lang, req.model, req.auto_correct):
                    status = memory_store(key, req.text, response)
                else:
                    status = "not_stored"
            except (sqlite3.Error, OSError, ValueError):
                pass
        response["memory"] = {"status": status, "estimated_calls_saved": 0}
    return response


@app.get("/translate/memory/stats")
def translation_memory_stats():
    try:
        return memory_stats()
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail="Translation memory unavailable") from exc
