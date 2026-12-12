import sqlite3
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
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


@app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
def translation_dashboard():
    return HTMLResponse(DASHBOARD_HTML, headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
    })


DASHBOARD_HTML = '''<!doctype html>
<html lang="mn"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Мэргүн · Орчуулга (Translation)</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#172945;font:15px/1.5 "Segoe UI",sans-serif}
header{background:#112540;color:white}main,nav{width:min(1120px,93%);margin:auto}nav,.row,.bar{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
nav{height:72px;font-size:21px;font-weight:700}nav svg{width:36px}#health{margin-left:auto;font-size:13px;color:#96ead7}
h1{font-size:clamp(24px,4vw,34px);letter-spacing:-.7px;margin:30px 0 20px}small{color:#576b83;font-weight:400;font-size:.82em}
h1 small{font-size:.54em}article,.stats,#report{background:white;border:1px solid #dbe2eb;border-radius:17px;box-shadow:0 5px 16px #15355506;overflow:hidden}
.grid,.stats{display:grid;grid-template-columns:1fr 1fr}.pane{padding:22px;min-width:0}.pane+ .pane{border-left:1px solid #dbe2eb;background:#fbfcff}
.row{justify-content:space-between;font-weight:600;min-height:36px}
textarea,#output,pre{font:18px/1.65 "Segoe UI",sans-serif;white-space:pre-wrap;overflow-wrap:anywhere;margin:16px 0;width:100%}
textarea,#output{height:205px;overflow:auto;border:none;resize:vertical;background:none;color:inherit;padding:4px}
#output:empty:before{content:"Орчуулга энд харагдана. (Your translation will appear here.)";color:#72839a}
button,select{font:inherit;background:#edf2f8;color:#1b426b;padding:8px 13px;border:none;border-radius:9px;cursor:pointer;font-weight:600}
button:hover{filter:brightness(.95)}button:disabled{opacity:.55;cursor:default}:focus-visible{outline:3px solid #56afcf}
.bar{border-top:1px solid #dbe2eb;padding:18px 22px;gap:20px}input{accent-color:#00786c;width:17px;height:17px;vertical-align:middle}
#run{margin-left:auto;color:white;background:#00786c;padding:13px 22px}
#report{padding:18px;margin-top:14px;border-left:5px solid #00786c}pre{font-size:15px;margin:0}
.stats{grid-template-columns:repeat(3,1fr);margin-bottom:34px}.stats div{padding:20px 24px;border-left:1px solid #e7edf3}
strong{display:block;font-size:30px;color:#00786c;font-variant-numeric:tabular-nums}h2{font-size:20px}
#notice{color:#984321}summary{cursor:pointer;font-weight:600}details{margin-top:12px}
@media(max-width:740px){.grid,.stats{grid-template-columns:1fr}.pane+.pane{border-top:1px solid #dbe2eb}textarea,#output{height:145px}.bar{gap:12px}#run{width:100%}.stats div{border-top:1px solid #eee}nav{font-size:17px}}
</style>
<header><nav><svg viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="11" fill="#72e3c7"/><path d="M9 29V12l11 12 11-12v17" fill="none" stroke="#112540" stroke-width="4" stroke-linejoin="round"/></svg>Мэргүн <small style="color:#bdd1e7">(Mergun)</small><span id="health"></span></nav></header>
<main><h1>Орчуулгын самбар <small>(Translation dashboard)</small></h1>
<form id="form"><article><div class="grid">
<section class="pane"><div class="row"><label for="source">Эх текст <small>(Source)</small></label><button type="button" id="sample">Жишээ (Example)</button></div>
<textarea id="source" required placeholder="Текстээ оруулна уу. (Enter your text.)"></textarea>
<div class="row"><small id="count"></small><button type="button" id="clear">Цэвэрлэх (Clear)</button></div></section>
<section class="pane"><div class="row"><label for="lang">Орчуулга <small>(Translation)</small></label><select id="lang"><option value="mn">Монгол (Mongolian)</option><option value="en">Англи (English)</option><option value="zh">Хятад (Chinese)</option><option value="ru">Орос (Russian)</option></select></div>
<div id="output" aria-live="polite"></div><div class="row"><small id="timing"></small><button type="button" id="copy" disabled>Хуулах (Copy)</button></div></section>
</div><div class="bar"><label><input type="checkbox" id="audit" checked> Шалгах <small>(Audit)</small></label>
<label><input type="checkbox" id="fix"> Автомат засвар <small>(Auto-correct)</small></label>
<label><input type="checkbox" id="memory"> Локал сан <small>(Memory)</small></label>
<button id="run">Орчуулах (Translate) →</button></div></article></form>
<p><small>Засвар болон санах ойг сонговол чанарын шалгалт автоматаар идэвхжинэ. (Correction and memory enable auditing.) Санах ойд тэнцсэн орчуулгыг энэ компьютерт хадгална. (Memory saves passing translations on this computer.)</small></p>
<div id="notice" role="status"></div><section id="report" hidden><pre id="summary"></pre><details id="before" hidden><summary>Анхны орчуулга (Original translation)</summary><pre id="original"></pre></details></section>
<div class="row"><h2>Санах ой <small>(Translation memory)</small></h2><button id="refresh">Шинэчлэх (Refresh)</button></div>
<div class="stats"><div>Хадгалсан <small>(Entries)</small><strong id="entries">—</strong></div><div>Дахин ашигласан <small>(Hits)</small><strong id="hits">—</strong></div><div>Хэмнэсэн дуудлага <small>(Est. API calls saved)</small><strong id="estimated_calls_saved">—</strong></div></div>
</main>
<script>
'use strict';
const el=id=>document.getElementById(id);
const source=el('source'), out=el('output'), audit=el('audit'), fix=el('fix'), memory=el('memory');
function reset(){
  out.textContent=el('notice').textContent=el('timing').textContent='';
  el('copy').disabled=el('report').hidden=true;
  el('original').textContent=el('summary').textContent='';
  el('count').textContent=Array.from(source.value).length+' тэмдэгт (characters)';
  el('run').disabled=!source.value.trim();
}
source.oninput=el('lang').onchange=reset;
el('sample').onclick=()=>{source.value='Liquidity fell 12%.';reset()};
el('clear').onclick=()=>{source.value='';reset();source.focus()};
function modes(){
  audit.disabled=fix.checked||memory.checked;
  if(audit.disabled) audit.checked=true;
}
fix.onchange=memory.onchange=modes;
el('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText(out.textContent);el('notice').textContent='Хууллаа. (Copied.)'}
  catch{el('notice').textContent='Текстийг сонгож хуулна уу. (Select the text and copy it.)'}
};
async function stats(){
  const ids=['entries','hits','estimated_calls_saved'];
  try{
    const r=await fetch('/translate/memory/stats',{cache:'no-store'});
    if(!r.ok) throw Error();
    const data=await r.json();
    ids.forEach(k=>el(k).textContent=data[k]);
    el('health').textContent='● Холбогдсон (Online)';
  }catch{
    ids.forEach(k=>el(k).textContent='—');
    el('health').textContent='Сан боломжгүй (Memory unavailable)';
  }
}
el('refresh').onclick=stats;
function report(data){
  const lines=[], a=data.audit;
  if(a){
    lines.push('Шалгалт (Audit) · '+a.status);
    const labels={missing_numbers:'Дутуу тоо (Missing numbers)',extra_numbers:'Илүү тоо (Extra numbers)',term_warnings:'Нэр томьёо (Terms)',omissions:'Орхигдсон утга (Omissions)',style:'Найруулга (Style)'};
    for(const [key,label] of Object.entries(labels)){
      for(const item of a[key]||[]) lines.push(label+' · '+(typeof item==='string'?item:item.term+' → '+item.expected));
    }
  }
  if(data.correction_status) lines.push('Засвар (Correction) · '+data.correction_status);
  if(data.memory) lines.push('Сан (Memory) · '+data.memory.status+'   ·   Хэмнэсэн дуудлага (Est. calls saved) '+data.memory.estimated_calls_saved);
  el('report').hidden=!lines.length;
  el('summary').textContent=lines.join('\\n');
  el('before').hidden=data.correction_status!=='applied';
  el('before').open=false;
  el('original').textContent=data.original_translation||'';
}
el('form').onsubmit=async e=>{
  e.preventDefault();
  if(el('run').disabled||!source.value.trim()) return;
  reset();
  const body={text:source.value,target_lang:el('lang').value,audit:audit.checked,auto_correct:fix.checked,use_memory:memory.checked};
  const controls=Array.from(e.currentTarget.elements);
  controls.forEach(c=>c.disabled=true);
  el('notice').textContent='Орчуулж байна… (Translating…)';
  const start=performance.now();
  try{
    const r=await fetch('/translate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    if(!r.ok) throw Error();
    const data=await r.json();
    out.textContent=data.translation;
    el('timing').textContent=((performance.now()-start)/1000).toFixed(2)+' секунд (seconds)';
    el('notice').textContent='';
    report(data);
  }catch{el('notice').textContent='Орчуулга амжилтгүй боллоо. (Translation failed.) Дахин оролдоно уу. (Please try again.)'}
  finally{controls.forEach(c=>c.disabled=false);modes();el('copy').disabled=!out.textContent;stats()}
};
reset();modes();stats();
</script></html>'''
