import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mergun_core import mergun_respond, mergun_build_code

app = FastAPI(title="Mergun AI Core API", version="0.1.0")


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    session_id: str | None = Field(default="default")


class CodeRequest(BaseModel):
    instruction: str = Field(..., min_length=1)
    filename: str | None = Field(default=None)


@app.get("/health")
def health():
    return {"status": "ok", "sandbox_dir": os.getenv("MERGUN_SANDBOX_DIR", "default")}


@app.post("/chat")
def chat(req: ChatRequest):
    try:
        try:
            result = mergun_respond(message=req.prompt, session_id=req.session_id)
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
