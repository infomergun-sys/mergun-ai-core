import os
import json
from datetime import datetime
from typing import Dict, Any
from model_router import ModelRouter
from config import PROJECT_DIR


class GuardrailedSelfImprover:
    """
    Undsen failiig shud gemteekhguigeer saijruulaltyn sanal beltgekh modul.
    """

    def __init__(self, base_dir: str | None = None) -> None:
        self.base_dir = str(base_dir or PROJECT_DIR)
        self.proposals_dir = os.path.join(self.base_dir, "proposals")
        os.makedirs(self.proposals_dir, exist_ok=True)
        self.router = ModelRouter()

    def propose_improvement(self, target_file: str, goal: str) -> Dict[str, Any]:
        safe_path = os.path.abspath(os.path.join(self.base_dir, target_file))
        if not safe_path.startswith(os.path.abspath(self.base_dir)):
            raise ValueError("Tosliin khavtasnaas gaduurkh faild khandakh khorio toi.")
        if not os.path.exists(safe_path):
            raise FileNotFoundError(f"Fail oldsongui: {target_file}")

        with open(safe_path, "r", encoding="utf-8") as f:
            source_code = f.read()

        snippet = source_code[:6000]

        system_prompt = (
            "Ta bol Mergun sistemiin kod ba arkhitekturyin saijruulaltyn shinjeech. "
            "Undsen ajillagaag evdekhgui, unshikh bolomjtoi, zardal bagatai, "
            "testlekh bolomjtoi saijruulaltyn sanal mongol kheleer garga."
        )
        user_prompt = (
            f"Zorilt: {goal}\n"
            f"Fail: {target_file}\n\n"
            f"Odoogiin kodny khesegt:\n```python\n{snippet}\n```\n\n"
            "Daraakh butstei khariulna uu:\n"
            "1. Gol saijruulaltyn sanaanuud\n"
            "2. Ersdel ba ankhaarakh zuils\n"
            "3. Sanal bolgoj bui kodny khesegt\n"
            "4. Testlekh alkhmuud"
        )

        result = self.router.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            task_type="self_improve",
            temperature=0.2,
            max_tokens=1600,
        )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        record = {
            "timestamp": timestamp,
            "target_file": target_file,
            "goal": goal,
            "provider": result["provider"],
            "model": result["model"],
            "usage": result.get("usage", {}),
            "proposal": result["text"],
        }

        out_path = os.path.join(self.proposals_dir, f"proposal_{timestamp}.json")
        with open(out_path, "w", encoding="utf-8") as out_f:
            json.dump(record, out_f, ensure_ascii=False, indent=2)

        return {
            "ok": True,
            "saved_to": out_path,
            "provider": result["provider"],
            "model": result["model"],
            "proposal": result["text"],
        }

def evaluate_chat_judge(core) -> dict:
    """Offline regression cases for the real judge and routing functions."""
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    cases = [
        ("valid", "OK\nGood", 1, True, "done"),
        ("lowercase", "ok", 1, True, "done"),
        ("request_revision", "FIX\nMissing evidence", 1, False, "fix"),
        ("negative", "NOT OK", 1, False, "fix"),
        ("empty", "", 1, False, "fix"),
        ("ambiguous", "OKAY", 1, False, "fix"),
        ("second_failure", "FIX", 2, False, "done"),
        ("second_success", "OK", 2, True, "done"),
    ]
    failed = []
    for label, verdict, turn, approved, route in cases:
        state = {"message": "A sufficiently long question for evaluation", "turns": turn,
                 "reply": "Sample answer"}
        model = Mock()
        model.invoke.return_value = SimpleNamespace(content=verdict)
        with patch.object(core, "_llm", return_value=model):
            state.update(core._judge_node(state))
        if state["approved"] != approved or core._route_chat(state) != route:
            failed.append(label)
    return {"passed": len(cases) - len(failed), "total": len(cases), "failed": failed}


def run_local_cycle(repair=False):
    """Only a reviewed rule may edit the judge. Never execute generated patches."""
    from pathlib import Path
    import subprocess
    import sys
    from apply_with_rollback import apply_candidate, PROJECT_DIR
    from evolution_logger import append_snapshot

    def measure():
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        command = ("import json, mergun_core; from self_improver import evaluate_chat_judge; "
                   "print(json.dumps(evaluate_chat_judge(mergun_core)))")
        output = subprocess.check_output([sys.executable, "-B", "-X", "utf8", "-c", command],
                                         cwd=PROJECT_DIR, env=env, timeout=90, encoding="utf-8")
        return json.loads(output.splitlines()[-1])

    before = measure()
    report = {"before": before, "action": "no_change"}
    if before["failed"]:
        report["action"] = "review_required"
        report["proposal"] = "Require an exact OK verdict and separate the retry limit from approval."
        path = PROJECT_DIR / "mergun_core.py"
        source = path.read_text(encoding="utf-8")
        changes = [
            ('first = verdict.splitlines()[0].upper() if verdict else "OK"',
             'first = verdict.splitlines()[0].strip().upper() if verdict else ""'),
            ('if "OK" in first or state.get("turns", 0) >= 2:', 'if first == "OK":'),
            ('return "done" if state.get("approved") else "fix"',
             'return "done" if state.get("approved") or state.get("turns", 0) >= 2 else "fix"'),
            ('    _store.remember(user_id=user_id, user_msg=message, assistant_msg=reply)',
             '    if not out.get("approved"):\n'
             '        return "Дахин шалгах шаардлагатай. (Needs further review.)\\n" + reply\n'
             '    _store.remember(user_id=user_id, user_msg=message, assistant_msg=reply)'),
        ]
        if all(source.count(old) == 1 for old, _ in changes):
            report["action"] = "proposed"
            if repair:
                candidate = Path(PROJECT_DIR) / "candidate_mergun_core.py"
                updated = source
                for old, new in changes:
                    updated = updated.replace(old, new)
                with candidate.open("x", encoding="utf-8", newline="\n") as out:
                    out.write(updated)
                try:
                    if path.read_text(encoding="utf-8") != source:
                        raise RuntimeError("Source changed during evaluation")
                    apply_candidate(path.name, candidate.name)
                finally:
                    candidate.unlink()
                report["after"] = measure()
                report["action"] = "repaired" if not report["after"]["failed"] else "review_required"
    append_snapshot("judge_cycle " + json.dumps(report))
    return report


_VERBS = ("climbed", "slipped", "surged", "plunged", "rallied", "tumbled")


def local_verb_proposal():
    import httpx
    schema = {"type":"object", "required":list(_VERBS), "additionalProperties":False,
              "properties":{v:{"type":"string","enum":["up","down"]} for v in _VERBS}}
    response = httpx.post("http://127.0.0.1:18082/v1/chat/completions",
        trust_env=False, timeout=60, json={
        "model":"qwen3-1.7b", "temperature":0, "max_tokens":160,
        "chat_template_kwargs":{"enable_thinking":False},
        "response_format":{"type":"json_schema","json_schema":{"name":"directions","schema":schema}},
        "messages":[{"role":"user","content":"Classify each stock price verb as up (increased) or down (decreased). Return JSON only: " + ", ".join(_VERBS)}]})
    response.raise_for_status()
    return json.loads(response.json()["choices"][0]["message"]["content"])


def qwen_review(issues):
    import httpx
    try:
        return trial_review(issues, suggest=local_verb_proposal)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
        return {"status":"local_model_unavailable_or_invalid"}


def trial_review(issues, *, build=False, suggest=None):
    import ast, difflib, hashlib, subprocess, sys
    from pathlib import Path
    if not any(row.get("kind") == "direction" and row.get("unresolved", 0) >= 2
               and (row.get("proposal") or {}).get("function") == "_direction_warning"
               for row in issues):
        return {"status": "no_supported_proposal"}
    path = Path(__file__).with_name("translator_helper.py")
    source = path.read_text(encoding="utf8")
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
             and n.name == "_direction_warning" and not n.decorator_list]
    if len(nodes) != 1:
        return {"status": "source_changed"}
    old = ast.get_source_segment(source, nodes[0])
    current = old
    old = old.replace("|climbed|surged", "").replace("|slipped|plunged", "").replace(', "climbed", "surged"', "")
    if hashlib.sha256(old.encode()).hexdigest() != "bb1948f461209bba13c1b5692969213021f5a0bade546a22c47621ba71557126":
        return {"status": "source_changed"}
    new = old.replace("rose|increased|gained", "rose|increased|gained|climbed|surged").replace(
        "fell|dropped", "fell|slipped|plunged|dropped").replace(
        '"rose", "increased", "gained"', '"rose", "increased", "gained", "climbed", "surged"')
    if current not in (old, new):
        return {"status": "source_changed"}
    if suggest is not None:
        if build or current != old:
            return {"status":"preview_unavailable"}
        labels = suggest()
        if (not isinstance(labels, dict) or set(labels) != set(_VERBS)
                or any(v not in ("up","down") for v in labels.values())):
            return {"status":"invalid_proposal"}
        up_words = [v for v in _VERBS if labels[v] == "up"]
        new = old.replace("rose|increased|gained", "rose|increased|gained|" + "|".join(_VERBS))
        new = new.replace('"gained"}', '"gained"' + "".join(', "' + v + '"' for v in up_words) + "}")
    cases = []
    for verb in ("rose", "fell", "increased", "dropped", "surged", "slipped", "climbed", "plunged"):
        up = verb in ("rose", "increased", "surged", "climbed")
        for word, positive in (("өссөн", True), ("буурсан", False)):
            cases.append((f"Price {verb} by 12%.", f"Үнэ 12% {word}.", up != positive))
    cases.extend([("Price did not rise.", "Үнэ буурсан.", False),
                  ("Price fell to 12%.", "Үнэ өссөн.", False)])
    if suggest is not None:
        for verb, positive in (("rallied", True), ("tumbled", False)):
            for word, rising in (("өссөн", True), ("буурсан", False)):
                cases.append((f"Gold prices {verb} 3%.", f"Алтны үнэ 3% {word}.", positive != rising))
    def measure(code):
        program = "import re\n" + code + "\ncases=" + repr(cases) + "\nprint([i for i,(a,b,w) in enumerate(cases) if bool(_direction_warning(a,b)) != w])"
        run = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", program],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=5, check=True,
            env={"SystemRoot": os.environ.get("SystemRoot", "")})
        return json.loads(run.stdout)
    try:
        before, after = measure(old), measure(new)
    except (subprocess.SubprocessError, OSError, ValueError):
        return {"status": "trial_failed"}
    if path.read_text(encoding="utf8") != source:
        return {"status": "source_changed"}
    if current == new:
        return {"status": "already_applied" if not after else "rejected", "failed_after": after}
    if source.count(old) != 1:
        return {"status": "source_changed"}
    if build and before and not after:
        return {"status": "verified", "source": source, "updated": source.replace(old,new,1),
                "gain": len(before), "cases": len(cases)}
    return {"status": "ready_for_review" if before and not after else "rejected",
            "cases": len(cases), "failed_before": before, "failed_after": after,
            "diff": "".join(difflib.unified_diff(source.splitlines(True),
                source.replace(old,new,1).splitlines(True), "a/"+path.name, "b/"+path.name))}


def ranked_review(issues, action="save", *, directory=None):
    import hashlib, sqlite3
    from contextlib import closing
    from pathlib import Path
    from apply_with_rollback import apply_candidate
    root = Path(__file__).resolve().parent
    folder = directory if directory is not None else root / "mergun_sandbox"
    folder.mkdir(exist_ok=True)
    with closing(sqlite3.connect(folder / "review_queue.sqlite3")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS fixes(
            id TEXT PRIMARY KEY, gain INTEGER, cases INTEGER, patch TEXT, state TEXT)""")
        if action == "list":
            return [dict(id=k, gain=g, cases=n, state=t) for k,g,n,t in db.execute(
                "SELECT id,gain,cases,state FROM fixes ORDER BY 1.0*gain/cases DESC,id")]
        result = trial_review(issues, build=True)
        if result["status"] != "verified":
            return result
        source, updated = result["source"], result["updated"]
        key = hashlib.sha256((source + chr(0) + updated).encode()).hexdigest()
        if action == "save":
            db.execute("INSERT OR IGNORE INTO fixes VALUES(?,?,?,?,?)",
                       (key,result["gain"],result["cases"],updated,"ready"))
            return dict(status="ready", id=key, gain=result["gain"], cases=result["cases"])
        if action != "apply" or directory is not None:
            return {"status":"blocked"}
        top = db.execute("""SELECT id,patch FROM fixes WHERE state='ready' AND id=?
                          ORDER BY 1.0*gain/cases DESC LIMIT 1""",(key,)).fetchone()
        if top != (key,updated):
            return {"status":"no_matching_candidate"}
        target = root / "translator_helper.py"
        candidate = root / "candidate_review.py"
        if not (root / "test_mergun.py").is_file() or target.is_symlink():
            return {"status":"blocked"}
        with candidate.open("x",encoding="utf8",newline="\n") as out:
            out.write(updated)
        try:
            if target.read_text(encoding="utf8") != source:
                return {"status":"source_changed"}
            apply_candidate(target.name,candidate.name)
        finally:
            candidate.unlink()
        db.execute("UPDATE fixes SET state='applied' WHERE id=?", (key,))
        return dict(status="applied",id=key,restart_required=True)


_FORMULAS = {
    "average": ("Return the arithmetic mean of the two numbers x and y.", [(2,4,3),(-3,3,0),(1,2,1.5),(0,0,0),(-4,-8,-6)]),
    "area": ("Return the area of a rectangle of width x and height y.", [(2,4,8),(0,5,0),(1,2,2),(2.5,4,10),(3,3,9)]),
    "discount": ("Return price x after a discount of y percent.", [(100,20,80),(50,0,50),(80,100,0),(75,10,67.5),(12.5,20,10)]),
    "change": ("Return percentage change from initial value x to final value y. x is positive.", [(10,12,20),(80,60,-25),(25,25,0),(5,0,-100),(8,9,12.5)]),
}


def formula_request(prompt):
    import httpx
    schema = {"type":"object","properties":{"expression":{"type":"string"}},
              "required":["expression"],"additionalProperties":False}
    r = httpx.post("http://127.0.0.1:18082/v1/chat/completions", trust_env=False, timeout=60,
        json={"model":"qwen3-1.7b","temperature":0,"max_tokens":96,
              "chat_template_kwargs":{"enable_thinking":False},
              "response_format":{"type":"json_schema","json_schema":{"name":"formula","schema":schema}},
              "messages":[{"role":"user","content":prompt}]})
    r.raise_for_status()
    return json.loads(r.json()["choices"][0]["message"]["content"])["expression"]


def check_formula(expr, cases):
    import ast, math, operator
    if not isinstance(expr,str) or not 0 < len(expr) <= 120:
        raise ValueError("invalid expression")
    tree = ast.parse(expr.strip(), mode="eval").body
    ops = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Div:operator.truediv}
    def compute(node,x,y):
        if isinstance(node,ast.Name) and node.id in ("x","y"):
            return float(x if node.id == "x" else y)
        if isinstance(node,ast.Constant) and type(node.value) in (float,int) and abs(node.value)<=10000:
            return float(node.value)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            return -compute(node.operand,x,y)
        if isinstance(node,ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](compute(node.left,x,y),compute(node.right,x,y))
        raise ValueError("unsupported expression")
    errors = []
    for x,y,want in cases:
        got = compute(tree,x,y)
        if not math.isclose(got,want,abs_tol=1e-9):
            errors.append(f"x={x}, y={y}: expected {want}, got {got}")
    return errors


def formula_trial(task):
    import ast
    import httpx
    description,cases = _FORMULAS[task]
    prompt = description + " Return a single Python expression using only x, y, numbers, parentheses and + - * / in JSON field expression."
    attempts = []
    for _ in range(2):
        try:
            expr = formula_request(prompt)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
            return dict(status="model_unavailable",attempts=attempts)
        try:
            errors = check_formula(expr,cases)
        except (ArithmeticError,ValueError,SyntaxError):
            errors = ["Invalid syntax, operation or division by zero."]
        attempts.append(errors)
        if not errors:
            return dict(status="passed",code="def calculate(x, y): return "+ast.unparse(ast.parse(expr.strip(), mode="eval").body),
                        cases=len(cases),attempts=attempts)
        prompt += " Fix your previous expression " + str(expr)[:120] + ". " + errors[0]
    return dict(status="rejected",attempts=attempts)


_TASK_PATTERNS = {
    "discount": r"\b(?:discounted price|price after (?:a |the )?discount|хөнгөлөлт(?:ийн|тэй)? (?:дараах |дараа )?(?:үнэ|үнийг|үнийн|дүн)|хямдарсан (?:үнэ|үнийг))",
    "change": r"\b(?:percent(?:age)? change|хувийн өөрчлөлт|өөрчлөлтийн хувь|хэдэн хувиар өөрчлөгд)",
    "average": r"\b(?:average|mean|дундаж)",
    "area": r"\b(?:area of (?:a |the )?rectangle|rectangle area|тэгш өнцөгтийн талбай)",
}


def plan_formulas(request):
    import re
    if not isinstance(request, str) or not 0 < len(request) <= 500:
        return []
    tasks = []
    normalized = re.sub(r"\bx\s+(?:and|болон|ба)\s+y\b", "x,y", request.casefold().strip())
    for part in re.split(r"\s+(?:and|болон|мөн|ба)\s+|[;\n]+", normalized):
        if re.search(r"\b(?:not|don't|without|биш|хэрэггүй|болих|битгий|weighted|geometric|жинлэсэн|геометр|median|медиан)\b", part):
            return []
        found = [name for name, pattern in _TASK_PATTERNS.items() if re.search(pattern,part)]
        if len(found) != 1:
            return []
        task = found[0]
        if task == "average" and not re.search(r"\b(?:two (?:numbers|values)|хоёр тоо|хоёр утг|2 тоо|хоёр тоон|x\s*[,/]\s*y)",part):
            return []
        if task not in tasks:
            tasks.append(task)
    return tasks


def coding_request(request):
    tasks = plan_formulas(request)
    if not tasks:
        return {"status":"needs_clarification","supported":list(_TASK_PATTERNS)}
    results = []
    for task in tasks:
        trial = formula_trial(task)
        if trial["status"] != "passed":
            return {"status":trial["status"],"failed_task":task,"plan":tasks}
        results.append({"task":task,"spec":_FORMULAS[task][0],
                        "code":trial["code"].replace("def calculate(", "def "+task+"(", 1),
                        "cases":trial["cases"],"attempts":len(trial["attempts"])})
    return {"status":"passed","plan":tasks,"functions":results}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--repair", action="store_true")
    actions.add_argument("--trial-review", action="store_true")
    actions.add_argument("--review-queue", choices=["save", "list", "apply"])
    actions.add_argument("--qwen-review", choices=["live", "demo"])
    actions.add_argument("--formula",choices=list(_FORMULAS))
    actions.add_argument("--task")
    args = parser.parse_args()
    if args.task is not None:
        report = coding_request(args.task)
    elif args.formula:
        report = formula_trial(args.formula)
    elif args.qwen_review == "demo":
        report = qwen_review([{"kind":"direction","unresolved":2,"proposal":{"function":"_direction_warning"}}])
        report["mode"] = "demo"
    elif args.review_queue == "list":
        report = ranked_review([], "list")
    elif args.trial_review or args.review_queue or args.qwen_review:
        from urllib.request import build_opener, ProxyHandler
        with build_opener(ProxyHandler({})).open("http://127.0.0.1:8012/translate/review", timeout=5) as reply:
            issues = json.load(reply)["issues"]
        report = qwen_review(issues) if args.qwen_review else (trial_review(issues) if args.trial_review else ranked_review(issues, args.review_queue))
    else:
        report = run_local_cycle(args.repair)
    print(json.dumps(report, indent=2))
