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
        assert "Орчуулгын самбар" in html and "fetch('/translate'," in html
        assert "auto_correct:" in html and "use_memory:" in html
    status, stats = http_json("GET", "/translate/memory/stats")
    assert status == 200 and {"hits", "entries", "estimated_calls_saved"} <= stats.keys()
    print("[PASS] /dashboard -> UTF-8, translation controls, memory stats")


if __name__ == "__main__":
    print(f"Running Mergun self-check tests against {BASE_URL} ...")
    test_health()
    test_dashboard()
    test_translate()
    test_translation_audit()
    test_auto_correct()
    test_translation_memory()
    test_chat()
    test_improve_proposal()
    test_memory_fallback_if_present()
    print("ALL TESTS PASSED!")