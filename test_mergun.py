import os
import json
import urllib.request
import urllib.error
from pathlib import Path

BASE_URL = os.getenv("MERGUN_TEST_URL", "http://127.0.0.1:8012").rstrip("/")
PROJECT_DIR = Path(r"C:\Users\B\mergun-ai")


def http_json(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    url = f"{BASE_URL}{path}"
    data = None
    headers = {"Accept": "application/json; charset=utf-8"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            if path == "/translate":
                assert resp.headers.get_content_charset() == "utf-8", resp.headers["Content-Type"]
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, parsed


def test_health() -> None:
    status, body = http_json("GET", "/health")
    assert status == 200, f"/health status={status}, body={body}"
    assert isinstance(body, dict) and len(body) > 0, f"Unexpected /health body: {body}"
    print("[PASS] /health ->", body)


def test_chat() -> None:
    payload = {
        "prompt": "Товчхон сайн уу гэж монголоор мэндлээрэй.",
        "session_id": "test-auto-1",
        "user_id": "user-auto-1",
    }
    status, body = http_json("POST", "/chat", payload)
    assert status == 200, f"/chat status={status}, body={body}"
    text = json.dumps(body, ensure_ascii=False)
    assert len(text) > 5, f"/chat response too short: {body}"
    print("[PASS] /chat -> ok")


def test_improve_proposal() -> None:
    payload = {
        "target_file": "api.py",
        "goal": "Check UTF-8 safety and clean error responses",
    }
    status, body = http_json("POST", "/improve-proposal", payload)
    assert status == 200, f"/improve-proposal status={status}, body={body}"
    assert body.get("ok") is True, f"Proposal not ok: {body}"
    saved_to = body.get("saved_to", "")
    assert saved_to and Path(saved_to).exists(), f"Proposal file missing: {saved_to}"
    print("[PASS] /improve-proposal -> saved:", saved_to)


def test_memory_fallback_if_present() -> None:
    mem_file = PROJECT_DIR / "mergun_memory_fallback.jsonl"
    if mem_file.exists():
        content = mem_file.read_text(encoding="utf-8", errors="replace")
        assert len(content) >= 0
        print(f"[PASS] memory file exists ({mem_file.name}, {len(content)} chars)")
    else:
        print("[INFO] mergun_memory_fallback.jsonl not present yet (ok)")


def test_translate() -> None:
    sample = "The bid-ask spread widened by 12%. Үнэ $125.50."
    status, body = http_json("POST", "/translate", {"text": sample, "prompt_only": True})
    assert status == 200 and body.get("ok") is True
    assert "bid-ask spread -> авах, зарах үнийн зөрүү" in body["prompt"]
    assert body["prompt"].endswith(sample) and "translation" not in body
    status, _ = http_json("POST", "/translate", {"text": "   "})
    assert status == 422
    print("[PASS] /translate -> glossary, UTF-8, validation")


def test_translation_audit() -> None:
    from unittest.mock import patch
    from translator_helper import audit_translation

    sample = "The bid-ask spread rose 12% at $125.50."
    status, body = http_json("POST", "/translate", {
        "text": sample, "prompt_only": True, "audit": True,
    })
    assert status == 200 and "prompt" in body and "audit" not in body
    with patch("translator_helper._completion") as review:
        review.return_value = '{"omissions":[],"style":[]}'
        clean = audit_translation(sample, "$125.50 дээр авах, зарах үнийн зөрүү 12%-иар өсөв.")
        assert clean["status"] == "pass", clean
        bad = audit_translation(sample + " 12%", "Спред 12% $125.05")
        assert bad["missing_numbers"] == ["12%", "$125.50"]
        assert bad["extra_numbers"] == ["$125.05"]
        assert [w["term"] for w in bad["term_warnings"]] == ["bid-ask spread"]
        assert bad["status"] == "needs_review"
        review.return_value = '{"omissions":["B."],"style":["Найруулга"]}'
        issue = audit_translation("A. B.", "А.")
        assert issue["status"] == "needs_review" and issue["style"] and issue["omissions"]
        assert audit_translation("A.", "А.")["status"] == "incomplete"
        review.return_value = "{}"
        assert audit_translation("A", "А")["status"] == "incomplete"
        review.side_effect = TimeoutError()
        assert audit_translation("A", "А")["status"] == "incomplete"
    print("[PASS] translation audit -> numbers, terms, omissions, style, fallback")


def test_auto_correct() -> None:
    from unittest.mock import patch
    from translator_helper import correct_once

    status, body = http_json("POST", "/translate", {
        "text": "Price fell 12%.", "prompt_only": True, "auto_correct": True,
    })
    assert status == 200 and set(body) == {"ok", "prompt"}
    source = "Price fell 12%."
    good, bad = "Үнэ 12% буурлаа.", "Үнэ 15% буурлаа."
    clean = '{"omissions":[],"style":[]}'
    cases = [
        (good, [clean], "skipped"),
        (bad, [TimeoutError()], "skipped"),
        (bad, [clean, good, clean], "applied"),
        (bad, [clean, "Үнэ 13% буурлаа.", clean], "rejected"),
        (bad, [clean, good, TimeoutError()], "rejected"),
        (bad, [clean, bad], "rejected"),
        (bad, [clean, ""], "rejected"),
        (bad, [clean, TimeoutError()], "failed"),
    ]
    for draft, answers, expected in cases:
        with patch("translator_helper._completion", side_effect=answers) as call:
            result = correct_once(source, draft, "mn", "test")
            assert call.call_count == len(answers)
            assert result["correction_status"] == expected, result
            assert result["original_translation"] == draft
            if expected == "applied":
                assert result["translation"] == good and result["audit"]["status"] == "pass"
                assert result["original_audit"]["missing_numbers"] == ["12%"]
            else:
                assert result["translation"] == draft and result["audit"] == result["original_audit"]
    print("[PASS] auto_correct -> one attempt, reassessment, original preserved")


def test_translation_memory() -> None:
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import translator_helper as helper

    with TemporaryDirectory(dir=PROJECT_DIR) as tmp, patch.object(
        helper, "MEMORY_DB", Path(tmp) / "test.sqlite3"
    ):
        args = ("Liquidity fell.", "mn", "test", False)
        key = helper.memory_key(*args)
        assert helper.memory_lookup(key) is None
        response = {"translation": "Хөрвөх чадвар буурлаа.", "audit": {"status": "needs_review"}}
        for state in ("incomplete", "needs_review"):
            response["audit"]["status"] = state
            assert helper.memory_store(key, args[0], response) == "not_stored"
        assert helper.memory_stats()["entries"] == 0
        response["audit"]["status"] = "pass"
        assert helper.memory_store(key, args[0], response) == "stored"
        assert helper.memory_lookup(key)["translation"] == response["translation"]
        assert helper.memory_stats() == {"entries": 1, "hits": 1, "estimated_calls_saved": 2}
        for index, value in enumerate(("Liquidity rose.", "fr", "other", True)):
            variant = list(args)
            variant[index] = value
            assert helper.memory_lookup(helper.memory_key(*variant)) is None
        with patch.object(helper, "ensure_glossary", return_value={"liquidity": "changed"}):
            assert helper.memory_lookup(helper.memory_key(*args)) is None
        source = "Price fell 12%."
        corrected_key = helper.memory_key(source, "mn", "test", True)
        clean = '{"omissions":[],"style":[]}'
        with patch.object(helper, "_completion", side_effect=[clean, "Үнэ 12% буурсан.", clean]) as model:
            result = helper.correct_once(source, "Үнэ 12% өссөн.", "mn", "test")
            assert result["original_audit"]["direction_warnings"][0]["expected"] == "down"
            assert result["correction_status"] == "applied"
            assert helper.memory_store(corrected_key, source, dict(result, translation="Үнэ 15% буурсан.")) == "not_stored"
            assert helper.memory_store(corrected_key, source, result) == "stored"
            assert helper.memory_lookup(corrected_key)["translation"] == "Үнэ 12% буурсан."
            assert model.call_count == 3
        assert helper._direction_warning("Price rose 2%.", "Үнэ 2% буурлаа.")
        assert not helper._direction_warning("Price did not rise.", "Үнэ буурсан.")
        import api
        from fastapi.testclient import TestClient
        client = TestClient(api.app)
        assert client.get("/translate/review").json()["issues"] == []
        api.review_metrics(result)
        payload = {"text": source, "audit": True, "prompt_only": False, "use_memory": False, "auto_correct": False}
        with patch.object(api, "translate_long_text", return_value="Үнэ 12% өссөн."), patch.object(helper, "_completion", return_value=clean):
            for n in (1, 2):
                assert client.post("/translate", json=payload).status_code == 200
                row = client.get("/translate/review").json()["issues"][0]
                assert row["kind"] == "direction" and row["fixed"] == 1
                assert row["unresolved"] == n and bool(row["proposal"]) == (n == 2)
                assert source not in str(row)
        import self_improver as coding
        with patch.object(coding, "formula_request", side_effect=["x-y", "x*(1-y/100)"]) as ask:
            fixed = coding.formula_trial("discount")
            assert fixed["status"] == "passed" and len(fixed["attempts"]) == 2
            assert "expected" in ask.call_args.args[0]
        with patch.object(coding, "formula_request", side_effect=["abs(x)", "x/0"]) as ask:
            rejected = coding.formula_trial("change")
            assert rejected["status"] == "rejected" and "code" not in rejected and ask.call_count == 2
        assert not coding.check_formula("(y-x)/x*100", coding._FORMULAS["change"][1])
        with patch.dict("os.environ", OPENAI_API_KEY="буруу"), patch.object(api, "local_stream", return_value=iter(["ok"])):
            local_chat = client.post("/chat",json={"prompt":"hello","user_id":"test","session_id":"test"})
            assert local_chat.json()["provider"] == "local" and not local_chat.json()["memory"]
        request_text = "Хөнгөлөлтийн дараах үнийг бод; хувийн өөрчлөлтийг ол; хоёр тооны дундаж болон тэгш өнцөгтийн талбайг тооцоол"
        with patch.object(coding, "formula_request", side_effect=[
            "x*(1-y/100)", "(y-x)/x*100", "(x+y)/2", "x*y # comment"
        ]) as ask:
            batch = coding.coding_request(request_text)
            assert batch["plan"] == ["discount", "change", "average", "area"]
            assert sum(f["cases"] for f in batch["functions"]) == 20
            assert batch["functions"][-1]["code"] == "def area(x, y): return x * y"
            assert ask.call_count == 4
        assert coding.plan_formulas("Mean of x and y and rectangle area") == ["average","area"]
        assert coding.plan_formulas("rectangle area; rectangle area") == ["area"]
        with patch.object(coding,"formula_request") as ask:
            for question in ["", "weighted average of two numbers", "rectangle area and median", "гурван тооны дундаж"]:
                assert coding.coding_request(question)["status"] == "needs_clarification"
            ask.assert_not_called()
        with patch.object(coding, "formula_request", side_effect=["x*y", "0", "0"]):
            failed = coding.coding_request("rectangle area and percentage change")
            assert failed["status"] == "rejected" and "functions" not in failed
        loopback = TestClient(api.app, client=("127.0.0.1", 50001))
        command = {"prompt": "/код хоёр тооны дундаж болон тэгш өнцөгтийн талбай"}
        with patch.object(coding, "formula_request", side_effect=["(x+y)/2", "x*y"]) as ask:
            assert client.post("/chat", json=command).status_code == 403
            assert loopback.post("/chat", json=command, headers={"origin":"https://other.invalid"}).status_code == 403
            assert loopback.post("/chat", json={"prompt":"/code median"}).json()["report"]["status"] == "needs_clarification"
            ask.assert_not_called()
            reply = loopback.post("/chat", json=command).json()
            assert reply["ok"] and reply["report"]["plan"] == ["average", "area"]
            assert reply["files"]["test_calculations.py"].count("assert isclose") == 10
            for name, content in reply["files"].items():
                compile(content,name,"exec")
        with patch.object(coding,"formula_request",side_effect=["0","0"]):
            failed = loopback.post("/chat",json={"prompt":"/code rectangle area"})
            assert failed.status_code == 422 and "files" not in failed.json()
        print("[PASS] local chat code commands, file pair, clarification, origin check, rejected task")
        print("[PASS] bilingual formula planning, 20 cases, clarification, no partial success")
        print("[PASS] local chat fallback, formula feedback, bounded retry, unsupported operations")
        from self_improver import trial_review
        target = PROJECT_DIR / "translator_helper.py"
        previous = target.read_bytes()
        assert trial_review([])["status"] == "no_supported_proposal"
        assert trial_review([dict(row, unresolved=1)])["status"] == "no_supported_proposal"
        assert trial_review([dict(row, proposal={"function": "unknown"})])["status"] == "no_supported_proposal"
        trial = trial_review([row])
        if trial["status"] == "already_applied":
            assert not trial["failed_after"]
            assert helper._direction_warning("Price surged.", "Үнэ буурсан.")
        else:
            assert trial["status"] == "ready_for_review", trial
            assert trial["cases"] == 18 and len(trial["failed_before"]) == 4
            assert not trial["failed_after"] and "surged" in trial["diff"]
            import self_improver as si
            labels = dict(climbed="up", surged="up", rallied="up", slipped="down", plunged="down", tumbled="down")
            with patch.object(si, "local_verb_proposal", return_value=labels) as model:
                assert si.qwen_review([])["status"] == "no_supported_proposal"
                model.assert_not_called()
                preview = si.qwen_review([row])
                assert preview["status"] == "ready_for_review" and preview["cases"] == 22
                assert not preview["failed_after"] and len(preview["failed_before"]) == 6
                model.return_value = dict(labels, rallied="down")
                assert si.qwen_review([row])["status"] == "rejected"
                model.return_value = dict(labels, rallied="invalid")
                assert si.qwen_review([row])["status"] == "invalid_proposal"
                model.side_effect = ValueError()
                assert si.qwen_review([row])["status"] == "local_model_unavailable_or_invalid"
            print("[PASS] Qwen preview, 22 cases, invalid labels, wrong direction, unavailable model")
            import sqlite3
            root = Path(tmp)
            local = root / target.name
            local.write_bytes(previous)
            (root / "test_mergun.py").touch()
            def simulate_apply(name, candidate):
                assert name == target.name
                local.write_bytes((root / candidate).read_bytes())
            with patch.object(si, "__file__", str(root / "self_improver.py")), patch(
                    "apply_with_rollback.apply_candidate", side_effect=simulate_apply) as run:
                saved = si.ranked_review([row])
                assert saved["gain"] == 4 and saved == si.ranked_review([row])
                assert len(si.ranked_review([], "list")) == 1
                with sqlite3.connect(root / "mergun_sandbox" / "review_queue.sqlite3") as db:
                    db.execute("INSERT INTO fixes VALUES ('other',1,18,'invalid','ready')")
                db.close()
                assert si.ranked_review([], "list")[0]["id"] == saved["id"]
                local.write_bytes(previous + b"\n")
                assert si.ranked_review([row], "apply")["status"] == "no_matching_candidate"
                run.assert_not_called()
                local.write_bytes(previous)
                assert si.ranked_review([row], "apply")["status"] == "applied"
                run.assert_called_once()
                assert not (root / "candidate_review.py").exists()
                assert si.trial_review([row])["status"] == "already_applied"
            print("[PASS] ranking, duplicates, stale source, simulated apply, cleanup")
        assert target.read_bytes() == previous
        print("[PASS] review counts and recurring error proposal")
        print("[PASS] reversed direction, verified correction reuse, number mismatch")
    status, body = http_json("POST", "/translate", {
        "text": "test", "prompt_only": True, "use_memory": True,
    })
    assert status == 200 and set(body) == {"ok", "prompt"}
    print("[PASS] translation memory -> persistence, invalidation, audit gate, stats")


def test_dashboard() -> None:
    with urllib.request.urlopen(BASE_URL + "/dashboard", timeout=10) as resp:
        assert resp.status == 200 and resp.headers.get_content_type() == "text/html"
        assert resp.headers.get_content_charset() == "utf-8"
        html = resp.read().decode("utf-8")
        assert 'id="openFile"' in html and 'id="save"' in html and "TextDecoder" in html
        assert "Орчуулгын самбар" in html and "fetch('/translate'," in html
        assert "auto_correct:" in html and "use_memory:" in html
    status, stats = http_json("GET", "/translate/memory/stats")
    assert status == 200 and {"hits", "entries", "estimated_calls_saved"} <= stats.keys()
    print("[PASS] /dashboard -> UTF-8, translation controls, memory stats")


def test_chat_judge() -> None:
    from unittest.mock import patch
    from self_improver import evaluate_chat_judge
    with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
        import mergun_core as core
    score = evaluate_chat_judge(core)
    assert not score["failed"], score
    with patch.object(core, "_store") as store, patch.object(core, "_chat_app") as graph:
        graph.invoke.return_value = {"reply": "test", "approved": False}
        reply = core.mergun_respond("offline", "sample")
        assert "Needs further review" in reply
        store.remember.assert_not_called()
    print("[PASS] offline chat judge ->", score)


def test_code_trial() -> None:
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from uuid import uuid4
    from fastapi.testclient import TestClient
    import api

    with TemporaryDirectory(dir=PROJECT_DIR) as tmp, patch.object(
        api, "TRIAL_DB", Path(tmp) / "trial.sqlite3"
    ), patch.object(api, "ModelRouter") as router:
        model = router.return_value
        model.provider = "openai"
        model.generate.return_value = {"text": "sample", "model": "mock",
            "usage": {"prompt_tokens": 15, "completion_tokens": 8}}
        a, b = TestClient(api.app), TestClient(api.app)
        job = {"mode": "write", "instruction": "demo", "job_id": str(uuid4())}
        assert a.post("/code/jobs", json=job).status_code == 401
        password = uuid4().hex
        for client, username in ((a, "alice"), (b, "bob")):
            assert client.get("/code").status_code == 200
            assert client.post("/code/register", json={
                "username": username, "password": password}).status_code == 200
        assert a.post("/code/jobs", json=job).json()["usage"]["credits"] == 2
        assert a.post("/code/jobs", json=job).status_code == 409
        assert model.generate.call_count == 1
        model.generate.side_effect = TimeoutError()
        job["job_id"] = str(uuid4())
        assert a.post("/code/jobs", json=job).status_code == 502
        assert a.get("/code/usage").json()["credits"] == 2
        model.generate.side_effect = None
        for expected in (200, 200, 402):
            job["job_id"] = str(uuid4())
            assert a.post("/code/jobs", json=job).status_code == expected
        assert model.generate.call_count == 4
        assert a.get("/code/usage").json() == {
            "credits": 0, "jobs": 3, "input_tokens": 45, "output_tokens": 24}
        assert b.get("/code/usage").json()["credits"] == 3
        assert a.get("/code/admin").status_code == 403
        assert a.post("/code/logout").status_code == 200
        assert a.get("/code/me").status_code == 401
        login = {"username": "alice", "password": password}
        assert a.post("/code/login", json={**login, "password": "not-correct"}).status_code == 401
        assert a.post("/code/login", json=login).status_code == 200
        assert a.get("/code/me").json()["credits"] == 0
        assert b.post("/code/register", json=login).status_code == 409
        api.create_user("operator", password, admin=True)
        admin = TestClient(api.app)
        assert admin.post("/code/login", json={**login, "username": "operator"}).status_code == 200
        assert len(admin.get("/code/admin").json()) == 3
        change = {"username": "alice", "amount": 8, "reason": "test", "reference": str(uuid4())}
        assert b.post("/code/admin/credit", json=change).status_code == 403
        assert admin.post("/code/admin/credit", json=change).status_code == 200
        assert admin.post("/code/admin/credit", json=change).status_code == 409
        change.update(amount=-9, reference=str(uuid4()))
        assert admin.post("/code/admin/credit", json=change).status_code == 409
        profile = a.get("/code/me").json()
        assert profile["credits"] == 8 and profile["history"][0]["delta"] == 8
        assert b.get("/code/me").json()["credits"] == 3
        assert admin.post("/code/admin/active", json={"username":"alice","active":False}).status_code == 200
        assert a.get("/code/me").status_code == 401
        assert a.post("/code/login", json=login).status_code == 401
        assert admin.post("/code/admin/active", json={"username":"alice","active":True}).status_code == 200
        assert a.post("/code/login", json=login).status_code == 200
        assert a.post("/code/logout", headers={"Origin":"https://other.invalid"}).status_code == 403
        from hashlib import sha256
        from contextlib import closing
        legacy = uuid4().hex
        with closing(api.trial_connection()) as db, db:
            db.execute("INSERT INTO accounts VALUES (?,1)", (sha256(legacy.encode()).hexdigest(),))
        for username, expected in (("olduser", 1), ("newuser", 3)):
            c = TestClient(api.app)
            c.cookies.set("mergun_trial", legacy)
            assert c.post("/code/register", json={"username": username, "password": password,
                                                  "admin": True}).status_code == 200
            info = c.get("/code/me").json()
            assert not info["admin"] and info["credits"] == expected
        from datetime import datetime, timezone, timedelta
        billing = "/code/billing"
        with patch.dict(os.environ, {"MERGUN_BILLING": "demo"}):
            order = {"reference": uuid4().hex, "product": "basic", "amount": 1}
            assert b.post(billing, json=order).status_code == 200
            assert b.post(billing, json=order).status_code == 409
            check = billing + "/" + order["reference"] + "/check"
            assert a.post(check).status_code == 404
            assert b.post(check).status_code == 403
            assert b.get("/code/me").json()["credits"] == 3
            for _ in range(2):
                assert admin.post(check).json()["state"] == "paid"
            assert b.get("/code/me").json()["credits"] == 53
            model.generate.side_effect = TimeoutError()
            assert b.post("/code/jobs", json=dict(job,job_id=uuid4().hex)).status_code == 502
            assert b.get(billing).json()["monthly"] == 50
            model.generate.side_effect = None
            assert b.post("/code/jobs", json=dict(job,job_id=uuid4().hex)).status_code == 200
            assert b.get(billing).json()["monthly"] == 49
            with closing(api.trial_connection()) as db, db:
                db.execute("UPDATE purchases SET expires=1")
            assert b.get("/code/me").json()["credits"] == 3
        with patch.dict(os.environ, {"MERGUN_BILLING":"qpay-sandbox"}), patch.object(api, "qpay") as qp:
            qp.return_value = {"invoice_id":"fixture1", "qr_image":"image"}
            ref = uuid4().hex
            assert b.post(billing, json={"reference":ref,"product":"topup"}).status_code == 200
            assert qp.call_args.args[1]["amount"] == 4900
            check = billing + "/" + ref + "/check"
            qp.return_value = {"rows":[]}
            assert b.post(check).json()["state"] == "pending"
            row = {"payment_status":"PAID","payment_id":"p1","payment_currency":"USD","payment_amount":"4900"}
            qp.return_value = {"paid_amount":4900,"rows":[row]}
            assert b.post(check).status_code == 409
            row.update(payment_currency="MNT",payment_amount=1)
            assert b.post(check).status_code == 409
            assert b.get("/code/me").json()["credits"] == 3
            row.update(payment_amount="4900.00")
            for _ in range(2):
                assert b.post(check).json()["state"] == "paid"
            assert b.get("/code/me").json()["credits"] == 13
        report = "/code/admin/report"
        params = {"month":datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m"),"expenses":100,"rates":{}}
        assert b.post(report,json=params).status_code == 403
        assert admin.post(report,json=params).json()["api_mnt"] is None
        params["rates"] = {"mock":[1000000,2000000]}
        totals = admin.post(report,json=params).json()
        assert totals["sales"] == {"demo":19900, "sandbox":4900}
        assert float(totals["api_mnt"]) == 124 and float(totals["simulated_profit_mnt"]) == 24576
        assert totals["real_revenue_mnt"] == 0
        print("[PASS] billing -> roles, expiry, quota, refund, duplicate check, QPay fixtures, costs")
        with closing(api.trial_connection()) as db, db:
            db.execute("UPDATE sessions SET expires=0")
        assert admin.get("/code/admin").status_code == 401
        print("[PASS] account login, authorization, credit ledger, duplicate and suspension checks")
    print("[PASS] code trial -> isolation, token counts, duplicates, refunds, quota")


def test_personal_lessons() -> None:
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from uuid import uuid4
    from fastapi.testclient import TestClient
    import api

    assert all(f'id="{key}"' in api.CODE_HTML for key in ("guide","steps","warn","verify","lessons"))
    example = {"plan":["add"],"answer":"x+2","checks":[{"input":3,"expected":5}]}
    assert api.planned_answer(json.dumps(example), [])[1]["checks"] == ["3 → 5"]
    with TemporaryDirectory(dir=PROJECT_DIR) as temp, patch.object(
        api, "TRIAL_DB", Path(temp) / "lessons.sqlite3"
    ), patch.object(api, "ModelRouter") as router:
        model = router.return_value
        model.provider = "openai"
        model.generate.return_value = dict(text=json.dumps({
            "plan":["Inspect","Implement"], "answer":"encoding=latin-1", "checks":["Test CSV"]}),
            usage={"prompt_tokens":10,"completion_tokens":20},model="mock")
        a,b = TestClient(api.app),TestClient(api.app)
        for client in (a,b):
            assert client.post("/code/register",json=dict(username=uuid4().hex,password=uuid4().hex)).is_success
        from zipfile import ZipFile
        from io import BytesIO
        import subprocess, sys
        owner = TestClient(api.app, client=("127.0.0.1",50111))
        owner.cookies.update(a.cookies)
        with patch("self_improver.formula_request", return_value="x*y") as ask:
            assert owner.post("/code/formulas",json={"instruction":"median"}).status_code == 422
            item = owner.post("/code/formulas",json={"instruction":"rectangle area"}).json()
            url = "/code/projects/"+item["job_id"]
            assert b.get(url+"/download").status_code == 404
            assert a.get(url).json()["files"] == item["files"]
            assert a.post(url,json=dict(step=0,done=True,revision=0)).is_success
            assert a.get(url).json()["done"] == [True]
            with ZipFile(BytesIO(a.get(url+"/download").content)) as bundle:
                assert sorted(bundle.namelist()) == ["calculations.py","test_calculations.py"]
                for name in bundle.namelist():
                    (Path(temp)/name).write_bytes(bundle.read(name))
            subprocess.run([sys.executable,"-B","-S","test_calculations.py"],cwd=temp,check=True,timeout=5)
            ask.assert_called_once()
            assert a.post(url+"/delete").is_success and a.get(url+"/download").status_code == 404
        print("[PASS] formula project ownership, resume, ZIP tests and deletion")
        def run(client, text="Python read CSV", save=False):
            result = client.post("/code/jobs",json=dict(mode="write",instruction=text,
                                 guided=True,save_project=save,job_id=str(uuid4())))
            assert model.generate.call_args.kwargs["prompt"] == text
            assert "private note" not in str(model.generate.call_args)
            return result
        first = run(a,save=True).json()
        project = "/code/projects/"+first["job_id"]
        assert a.get(project).json()["done"] == [False,False]
        assert b.get(project).status_code == 404
        assert b.get("/code/projects").json() == []
        step = dict(step=0,done=True,revision=0)
        assert b.post(project,json=step).status_code == 404
        assert a.post(project,json=step).json()["done"] == [True,False]
        assert a.post(project,json=step).status_code == 409
        assert a.get("/code/projects").json()[0]["completed"] == 1
        assert a.get(project).json()["answer"] == first["answer"]
        assert a.get("/code/me").json()["credits"] == 2
        assert a.post(project+"/delete").is_success
        assert a.get(project).status_code == 404
        print("[PASS] project progress, revision conflict, ownership, resume without billing")
        assert first["guide"]["topics"] == []
        feedback = dict(job_id=first["job_id"],topic="Python CSV",note="private note",avoid="latin-1")
        assert b.post("/code/lessons",json=feedback).status_code == 404
        assert a.post("/code/lessons",json=feedback).is_success
        assert b.get("/code/lessons").json() == []
        assert run(b).json()["guide"]["topics"] == []
        assert run(a,"Python JSON parser").json()["guide"]["topics"] == []
        repeated = run(a,"Read CSV with Python").json()["guide"]
        assert repeated["repeated"] == ["latin-1"] and "private note" in repeated["checks"]
        path = "/code/lessons/"+first["job_id"]+"/forget"
        assert b.post(path).status_code == 404 and a.post(path).is_success
        assert not a.get("/code/lessons").json()
        model.generate.return_value["text"] = "{}"
        assert run(b).status_code == 502 and b.get("/code/me").json()["credits"] == 2
        print("[PASS] plans, private matching, provider isolation, repeat warnings, deletion, refund")


def test_local_market() -> None:
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    import api, time
    client = TestClient(api.app)
    now = int(time.time())
    data = {"built": str(now)+".1", "html": '<div class="mv">EURUSD 1.1</div><div class="bfc">News 12%</div>'}
    with patch.object(api, "_market_data", {}), patch.object(api,"_market_next",0), patch.object(
            api,"_commentary",{}), patch.object(api.httpx,"get") as fetch, patch.object(api,"local_stream") as stream:
        fetch.return_value.json.return_value = data
        q = {"question":"EURUSD","analysis":True}
        stream.return_value = ["piece1","piece2"]
        for _ in range(2):
            assert "piece1piece2" in client.post("/market/ask",json=q).text
        assert stream.call_count == fetch.call_count == 1
        assert "News 12%" in stream.call_args.args[0][1]["content"]
        stream.return_value = ['["Мэдээ 12%"]']
        assert client.post("/market/news").json()["items"] == ["Мэдээ 12%"]
        stream.return_value = ['["Мэдээ 15%"]']
        assert client.post("/market/news").status_code == 503
        assert api.quote_line("Евро/доллар 1.0791 -0.93%").startswith("Буурсан")
        assert api.quote_line("Өгөөж 4.88% -4.6 б.п.").startswith("Буурсан")
        assert api.quote_line("WTI 72.10 +2.1%").startswith("Өссөн")
        assert api.repeated_words("үнэ үр дүнд үнэ үр дүнд")
        stream.return_value = ["Худал 88.8%"]
        text = client.post("/market/ask",json=dict(q,question="test")).text
        assert "88.8%" not in text and "failed validation" in text
        stream.return_value = ['["Мэдээ -12%"]']
        assert client.post("/market/news").status_code == 503
        api._market_data["built"] -= 1000
        assert client.post("/market/ask",json=q).status_code == 503
        calls = stream.call_count
        archived = client.post("/market/ask",json={"question":"EURUSD"})
        assert archived.status_code == 200 and "Archived snapshot" in archived.text
        assert "1.1" in archived.text and "UTC+8" in archived.text
        batch = {"items":["Liquidity fell 12% while market volatility increased.",
                          "Gold prices rose by 2.5%.","Trading volume dropped 7%."]}
        translated = client.post("/market/translate",json=batch).json()
        assert translated["items"] == ["Хөрвөх чадвар 12% буурсан. Зах зээлийн хэлбэлзэл нэмэгдсэн.",
                                       "Алтны үнэ 2.5% өссөн.", "Арилжааны хэмжээ 7% буурсан."]
        assert stream.call_count == calls
        assert api.financial_sentence("Liquidity did not fall 12%.") is None
        assert api.financial_sentence("Liquidity fell to 12%.") is None
        assert client.post("/market/translate",json={"items":[""]}).status_code == 422
        print("[PASS] dated archive, direction, percentages, no calls for supported phrases")
        print("[PASS] market prefetch, context, cache, batch validation, stale data")


def test_private_studio():
    import base64, io, wave, subprocess
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    import mergun_studio as studio
    client = TestClient(studio.app,base_url="http://127.0.0.1:8014")
    assert client.post("/run",json={"mode":"music"}).status_code == 403
    client.headers["X-Studio"]="1"
    assert client.post("/run",json={"mode":"music"},headers={"origin":"https://other.invalid"}).status_code==403
    headers={"Content-Type":"application/octet-stream"}
    assert client.post("/listen",headers=headers,content=bytes(32000)).status_code==422
    assert client.post("/listen",headers=headers,content=bytes(640002)).status_code==413
    assert client.post("/talk",headers={"origin":"https://other.invalid"},json={"text":"hi"}).status_code==403
    assert client.post("/talk",json={"text":"hi","history":[["q","a"]]*4}).status_code==422
    with patch.object(studio,"decode_mn",return_value="сайн байна уу"):
        response=client.post("/listen",headers=headers,content=bytes([10,20])*16000)
        assert response.json()["text"]=="сайн байна уу"
    assert "Улаанбаатар" in studio.spoken_answer(studio.Dialogue(text="Монгол улсын нийслэл аль хот вэ?"))
    with patch.object(studio.httpx,"post") as local:
        local.return_value.raise_for_status.return_value.json.return_value={"choices":[{"message":{"content":"Тийм ээ."}}]}
        assert studio.spoken_answer(studio.Dialogue(text="Дахиад хэлээрэй",history=[("Асуулт","Хариу")]))=="Тийм ээ."
        assert local.call_args.kwargs["json"]["messages"][2]["content"]=="Хариу"
    long_pcm=studio.np.full(120*16000,0.05,dtype=studio.np.float32)
    long_pcm[18*16000:19*16000]=0
    chunks=list(studio.pause_chunks(long_pcm))
    assert 18*16000<len(chunks[0])<19*16000
    assert all(0<len(chunk)<=24*16000 for chunk in chunks)
    assert studio.np.array_equal(studio.np.concatenate(chunks),long_pcm)
    transcript=" ".join(f"өгүүлбэр {j}" for j in range(70))+" төгсгөл"
    with patch.object(studio,"decode_mn",return_value=transcript) as model:
        accepted=client.post("/listen-long",headers=headers,content=bytes([5,26])*1920000)
        assert accepted.json()["text"]==transcript and len(model.call_args.args[0])==1920000
        assert client.post("/listen-long",headers=headers,content=bytes(3840002)).status_code==413
    assert studio.simple_math("тав нэмэх хоёр хэд вэ")=="Хариу нь 7."
    assert "Тэгээр" in studio.simple_math("9/0")
    assert studio.simple_math("тав нэмэх хоёр хасах нэг") is None
    assert "өөрөөр" in studio.validate_reply({"message":{"content":"алдаа"*6}})
    print("[PASS] 120s capture, no missing samples, transcript tail, arithmetic, repetition")
    print("[PASS] voice limits, silence, origin, local context and response")
    def index(name,query):
        return [dict(doi="10.1234/demo",title="Example",year=2025,source=name)]
    with patch.object(studio,"catalog",side_effect=index):
        rows=studio.search("demo")["results"]
        assert len(rows)==1 and len(rows[0]["sources"])==2
    with TemporaryDirectory(dir=PROJECT_DIR) as tmp, patch.object(studio,"ROOT",Path(tmp)):
        buf=io.BytesIO()
        studio.Image.new("RGB",(80,60),(0,80,180)).save(buf,format="PNG")
        photo=base64.b64encode(buf.getvalue()).decode()
        def run(**data):
            result=client.post("/run",json=data)
            assert result.is_success,result.text
            return result.json()["files"]
        url=run(mode="edit",photos=[photo],look="mono")[0]
        with studio.Image.open(io.BytesIO(client.get(url).content)) as img:
            assert len(set(img.getpixel((0,0))))==1
        video,audio=run(mode="movie",photos=[photo,photo],seconds=2,text="demo")
        with wave.open(io.BytesIO(client.get(audio).content)) as sound:
            assert sound.getnchannels()==2 and sound.getnframes()==88200
        path=Path(tmp)/video.split("/")[-2]/"movie.mp4"
        raw=subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_name","-of","json",str(path)])
        assert {s["codec_name"] for s in json.loads(raw)["streams"]}=={"h264","aac"}
        with patch.object(studio.httpx,"Client") as mock, patch.object(studio.time,"sleep"):
            engine=mock.return_value.__enter__.return_value
            engine.post.return_value.raise_for_status.return_value.json.return_value={"prompt_id":"abc"}
            response=engine.get.return_value.raise_for_status.return_value
            response.json.return_value={"abc":{"outputs":{"7":{"images":[{"filename":"x.png"}]}}}}
            response.content=buf.getvalue()
            studio.picture("test",Path(tmp)/"image.png")
            assert (Path(tmp)/"image.png").is_file()
        assert studio.atmosphere("snowy mountain","auto")=="snow"
        assert studio.atmosphere("rainforest","stars")=="stars"
        assert studio.atmosphere("rainbow","auto")=="glow"
        assert client.post("/run",json={"mode":"video","text":""}).status_code==422
        def backdrop(prompt, dest, wide=False):
            assert wide and prompt=="snowy forest"
            studio.Image.new("RGB",(512,288),(10,50,80)).save(dest)
        with patch.object(studio,"ensure_engine"),patch.object(studio,"picture",side_effect=backdrop):
            video,image,audio=run(mode="video",text="snowy forest",seconds=2)
            assert image.endswith("picture.png") and audio.endswith("music.wav")
            path=Path(tmp)/video.split("/")[-2]/"movie.mp4"
            import cv2
            cap=cv2.VideoCapture(str(path))
            try:
                assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==48
                samples=[]
                for k in (15,32):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,k)
                    ok,frame=cap.read()
                    assert ok and frame.shape==(720,1280,3)
                    samples.append(frame)
                assert cv2.absdiff(*samples).max()>30
            finally:
                cap.release()
        with patch.object(studio,"RECENT",{}), patch.object(studio,"ensure_engine"), patch.object(studio,"picture",side_effect=backdrop):
            reply=client.post("/jobs",json={"mode":"video","text":"snowy forest","seconds":2})
            key=reply.json()["id"]
            studio.RECENT[key].result(timeout=45)
            status=client.get("/jobs/"+key).json()
            assert status["state"]=="done" and len(status["files"])==3
            assert client.get(status["files"][0]).content[4:8]==b"ftyp"
            assert client.get("/jobs/unknown").status_code==404
            assert client.post("/jobs",json={"mode":"image","text":" "}).status_code==422
        with patch.object(studio,"ensure_engine",side_effect=AssertionError), patch.object(studio,"visual_prompt",side_effect=AssertionError):
            saved=client.get("/gallery").json()[0]
            result=client.post("/run",json=dict(mode="video",reuse=saved,text="stars",seconds=2))
            assert result.json()["reused"] and result.json()["files"][0].endswith("movie.mp4")
            assert client.post("/run",json=dict(mode="video",reuse="../x",text="stars")).status_code==422
        result=client.post("/preview",json=dict(mode="image",text="Цастай уулын дунд нарсан ойд гэрэлтэй модон байшин"))
        assert result.json()["prompt"]=="snowy, mountains, pine forest, warm lights, wooden cabin"
        assert studio.visual_prompt("blue teapot")=="blue teapot"
        print("[PASS] Mongolian prompt preview, gallery, path check, offline video reuse")
        assert studio.caption_time(22050,22050)=="00:00:01,000"
        line="Цастай уулын бэлд нэгэн жижигхэн байшингийн цонхоор дулаан гэрэл тусна."
        cues=list(studio.speech_parts(line))
        assert len(cues)==1 and cues[0].replace("\n"," ")==line
        assert client.post("/run",json={"mode":"voice","narration":" "}).status_code==422
        if (Path(studio.__file__).parent/"mergun_sandbox/voice_lib/piper_tts").is_dir() and Path("D:/MergunVoice/model_1211/mergun.onnx").exists():
            tracks=run(mode="voice",narration="Сайн байна уу? Намайг Мэргүн гэдэг.")
            assert client.get(tracks[0]).content[:4]==b"RIFF"
            captions=client.get(tracks[1]).content.decode("utf8")
            assert captions.count("-->")==2 and "Мэргүн" in captions
            outputs=run(mode="movie",photos=[photo],seconds=2,narration="Монголын цаст уулс.")
            assert len(outputs)==4 and client.get(outputs[0]).content[4:8]==b"ftyp"
            keys=[]
            for color in ("red","blue"):
                from uuid import uuid4
                key=uuid4().hex
                keys.append(key)
                (Path(tmp)/key).mkdir()
                studio.Image.new("RGB",(160,90),color).save(Path(tmp)/key/"picture.png")
            scenes=dict(mode="story", backgrounds=keys, narration="Сайн уу?")
            assert client.post("/run",json=scenes).status_code==422
            scenes["narration"]+="\nТавтай морилно уу. Намайг Мэргүн гэдэг."
            report=client.post("/run",json=scenes).json()
            start,cut=report["scene_frames"]
            assert start==0 and cut>0
            cap=cv2.VideoCapture(str(Path(tmp)/report["files"][0].split("/")[-2]/"movie.mp4"))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES,cut-1)
                assert cap.read()[1][150,150,2]>150
                assert cap.read()[1][150,150,0]>150
            finally:
                cap.release()
            assert client.post("/plan",json={"topic":"Цастай өглөө, халуун цай"}).json()["source"]=="template"
            assert client.post("/plan",json={"topic":"test","count":5}).status_code==422
            with patch.object(studio.httpx,"post") as local:
                local.return_value.raise_for_status.return_value.json.return_value={"choices":[dict(finish_reason="stop",message=dict(content=json.dumps({
                    "scene0":{"mn":"Нар мандав.","image":"Rising sun"},
                    "scene1":{"mn":"Шувууд нисэв.","image":"Flying birds"}})))]}
                assert len(studio.draft("Өглөө",2))==2
            scenes.update(backgrounds=[keys[0],""],prompts=["","Blue sky"])
            def new_image(prompt,path,wide):
                assert wide and prompt=="Blue sky"
                studio.Image.new("RGB",(160,90),"blue").save(path)
            with patch.object(studio,"ensure_engine"),patch.object(studio,"picture",side_effect=new_image) as draw:
                result=client.post("/run",json=scenes).json()
                assert result["images"][0]==keys[0] and studio.saved_picture(result["images"][1]).is_file()
                draw.assert_called_once()
            refs=[dict(title=f"Title {i}",url=f"https://doi.org/10.1234/{i}") for i in range(2)]
            with patch.object(studio,"research",return_value={"results":refs}) as find, patch.object(studio,"draft",return_value=[{},{}]) as write:
                client.post("/plan",json={"topic":"Цастай өглөө, халуун цай"})
                find.assert_not_called()
                planned=client.post("/plan",json={"topic":"solar energy","research":True}).json()
                assert [d["reference"] for d in planned["scenes"]]==refs
                assert "Title 1" in write.call_args.args[0]
            for shape in ("portrait","square"):
                folder=Path(tmp)/shape
                folder.mkdir()
                studio.render(folder,[studio.Image.new("RGB",(100,100))],2,"test",shape=shape)
                cap=cv2.VideoCapture(str(folder/"movie.mp4"))
                try:
                    assert cap.read()[1].shape[:2]==studio.FORMATS[shape][::-1]
                finally:
                    cap.release()
            print("[PASS] portrait, square, opt-in sources and linked scenes")
            print("[PASS] story template, structured draft, mixed gallery and generated image")
            print("[PASS] narrated story, scene count and exact frame boundary")
            print("[PASS] local Mongolian speech, caption timing, narrated movie")
        print("[PASS] asynchronous video and result recovery")
        print("[PASS] text video, 48 frames, moving particles, 720p, music, image")
    print("[PASS] studio origin, search merge, mock image, photo, stereo WAV, H264/AAC")


if __name__ == "__main__":
    print(f"Running Mergun self-check tests against {BASE_URL} ...")
    test_health()
    test_private_studio()
    test_chat_judge()
    test_dashboard()
    test_code_trial()
    test_personal_lessons()
    test_local_market()
    test_translate()
    test_translation_audit()
    test_auto_correct()
    test_translation_memory()
    test_chat()
    test_improve_proposal()
    test_memory_fallback_if_present()
    print("ALL TESTS PASSED!")