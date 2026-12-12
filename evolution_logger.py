import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(r"C:\Users\B\mergun-ai")
PROPOSALS_DIR = PROJECT_DIR / "proposals"
BACKUPS_DIR = PROJECT_DIR / "backups"
LOG_FILE = PROJECT_DIR / "mergun_evolution_log.jsonl"


def classify_note(note: str) -> str:
    lowered = (note or "").lower()
    if "rollback" in lowered:
        return "rollback"
    if "applied" in lowered:
        return "applied"
    return "checkpoint"


def summarize_state(note: str = "checkpoint") -> dict:
    proposals = sorted(PROPOSALS_DIR.glob("*.json")) if PROPOSALS_DIR.exists() else []
    backups = sorted(BACKUPS_DIR.glob("*.bak")) if BACKUPS_DIR.exists() else []

    latest_proposal = proposals[-1].name if proposals else None
    latest_backup = backups[-1].name if backups else None

    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": classify_note(note),
        "proposal_count": len(proposals),
        "backup_count": len(backups),
        "latest_proposal": latest_proposal,
        "latest_backup": latest_backup,
        "note": note,
    }


def append_snapshot(note: str = "checkpoint") -> dict:
    record = summarize_state(note)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def get_recent_records(limit: int = 5) -> list[dict]:
    if not LOG_FILE.exists():
        return []
    lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    result: list[dict] = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            result.append(json.loads(line))
        except Exception:
            continue
    return result


def get_last_by_status(status_name: str) -> dict | None:
    if not LOG_FILE.exists():
        return None
    target = (status_name or "").strip().lower()
    lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if str(item.get("status", "")).lower() == target:
                return item
        except Exception:
            continue
    return None


if __name__ == "__main__":
    snap = append_snapshot("automated_checkpoint")
    print(json.dumps(snap, ensure_ascii=False, indent=2))