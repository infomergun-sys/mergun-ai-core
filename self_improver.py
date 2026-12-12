import os
import json
from datetime import datetime
from typing import Dict, Any
from model_router import ModelRouter


class GuardrailedSelfImprover:
    """
    Undsen failiig shud gemteekhguigeer saijruulaltyn sanal beltgekh modul.
    """

    def __init__(self, base_dir: str = r"C:\Users\B\mergun-ai") -> None:
        self.base_dir = base_dir
        self.proposals_dir = os.path.join(base_dir, "proposals")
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