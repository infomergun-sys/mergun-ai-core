import sys
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from evolution_logger import append_snapshot

PROJECT_DIR = Path(r"C:\Users\B\mergun-ai")
BACKUPS_DIR = PROJECT_DIR / "backups"
PYTHON_EXE = Path(r"C:\Users\B\AppData\Local\Programs\Python\Python312\python.exe")


def run_cmd(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        args,
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip()


def apply_candidate(target_rel: str, candidate_rel: str) -> None:
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = (PROJECT_DIR / target_rel).resolve()
    candidate_path = (PROJECT_DIR / candidate_rel).resolve()

    if not str(target_path).startswith(str(PROJECT_DIR.resolve())):
        raise ValueError("Target path outside project directory.")
    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate file not found: {candidate_path}")
    if target_rel == "mergun_studio.py" and not target_path.exists():
        if target_path != PROJECT_DIR / target_rel or candidate_path != PROJECT_DIR / "candidate_mergun_studio.py":
            raise ValueError("Unexpected studio path")
        data = candidate_path.read_bytes()
        compile(data.decode("utf8"),target_rel,"exec")
        with target_path.open("xb") as out:
            try:
                out.write(data)
                out.close()
                for args in (["-m","py_compile",str(target_path)], [str(PROJECT_DIR/"test_mergun.py")]):
                    code, log = run_cmd([str(PYTHON_EXE),*args])
                    print(log)
                    if code:
                        raise RuntimeError("New module check failed")
                append_snapshot("applied_ok:"+target_rel)
                print("[PASS] Auto-test passed after apply!")
            except BaseException:
                out.close()
                if target_path.read_bytes() == data:
                    target_path.unlink()
                append_snapshot("rollback_new:"+target_rel)
                raise
        return
    if not target_path.exists():
        raise FileNotFoundError(f"Target file not found: {target_path}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUPS_DIR / f"{target_path.name}.{ts}.bak"
    shutil.copy2(target_path, backup_path)
    print(f"[BACKUP] Saved -> {backup_path}")

    shutil.copy2(candidate_path, target_path)
    print(f"[APPLY] Copied {candidate_path.name} -> {target_path.name}")

    code, out = run_cmd([str(PYTHON_EXE), "-m", "py_compile", str(target_path)])
    if code != 0:
        print(f"[FAIL] py_compile failed:\n{out}")
        shutil.copy2(backup_path, target_path)
        print(f"[ROLLBACK] Restored {target_path.name} from backup.")
        append_snapshot(f"rollback_py_compile:{target_path.name}")
        sys.exit(1)
    print("[PASS] py_compile ok")

    test_script = PROJECT_DIR / "test_mergun.py"
    if test_script.exists():
        t_code, t_out = run_cmd([str(PYTHON_EXE), str(test_script)])
        print(t_out)
        if t_code != 0:
            print("[FAIL] test_mergun.py failed!")
            shutil.copy2(backup_path, target_path)
            print(f"[ROLLBACK] Restored {target_path.name} from backup.")
            append_snapshot(f"rollback_test_fail:{target_path.name}")
            sys.exit(1)
        print("[PASS] Auto-test passed after apply!")

    append_snapshot(f"applied_ok:{target_path.name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python apply_with_rollback.py <target_file> <candidate_file>")
        sys.exit(2)
    apply_candidate(sys.argv[1], sys.argv[2])