"""Shared function library for run_python (#32): starter functions plus ones agents save.

Every function in the library is preloaded into the sandbox, so agents call them instead
of rewriting the same analysis each lap. Functions only get snapshot data as arguments
(the sandbox has nothing else), so a saved function can't reach the future.

- library/starter/*.py: written and tested by us, always there
- save_function(name, code): an agent adds one; accepted only if it's a single
  documented function that defines cleanly in the sandbox
- Where saved functions live is per run by default (independent runs); pass a shared
  directory for cross-race memory.
"""

from __future__ import annotations

import ast
import json
import uuid
import re
from pathlib import Path

STARTER = Path(__file__).resolve().parents[1] / "library" / "starter"
MAX_FUNCTIONS = 40


class Library:
    """Starter functions plus what agents saved. A saved function can carry knowledge of the
    race it was written in (e.g. `return 34  # SC lap`), so a run sees only functions saved
    in this run, or in a different race; never another run's functions from the same race."""

    def __init__(self, saved_dir: Path | str | None = None, *, race_id: str | None = None):
        self.saved_dir = Path(saved_dir) if saved_dir else None
        self.race_id = race_id
        self.session = uuid.uuid4().hex          # this run

    def _visible(self, f: Path) -> bool:
        meta = f.with_suffix(".json")
        if not meta.exists():
            return self.race_id is None           # unknown origin: only when not tracking races
        m = json.loads(meta.read_text())
        return m.get("session") == self.session or (m.get("race_id") != self.race_id)

    def _files(self) -> list[Path]:
        files = sorted(STARTER.glob("*.py"))
        if self.saved_dir and self.saved_dir.exists():
            files += [f for f in sorted(self.saved_dir.glob("*.py")) if self._visible(f)]
        return files

    def functions(self) -> list[dict]:
        out = []
        for f in self._files():
            code = f.read_text()
            fn = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
            out.append({"name": fn.name, "code": code, "doc": (ast.get_docstring(fn) or "").split("\n")[0],
                        "signature": f"{fn.name}({ast.unparse(fn.args)})",
                        "origin": "starter" if f.parent == STARTER else "saved"})
        return out

    def listing(self) -> list[dict]:
        return [{k: f[k] for k in ("signature", "doc", "origin")} for f in self.functions()]

    def save(self, name: str, code: str, snap) -> dict:
        from tools.sandbox import run_python
        if self.saved_dir is None:
            return {"error": "this run has no library to save into"}
        if not re.fullmatch(r"[a-z_][a-z0-9_]{2,40}", name or ""):
            return {"error": "name must be a lowercase python identifier, 3-40 characters"}
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return {"error": f"syntax error: {e}"}
        defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        others = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
        if len(defs) != 1 or defs[0].name != name or others:
            return {"error": f"code must be exactly one function named {name} (imports allowed)"}
        if not ast.get_docstring(defs[0]):
            return {"error": "add a docstring saying what the function returns"}
        if any(f["name"] == name for f in self.functions()) or (
                self.saved_dir.exists() and (self.saved_dir / f"{name}.py").exists()):
            return {"error": f"{name} already exists; pick another name"}
        if len(self.functions()) >= MAX_FUNCTIONS:
            return {"error": "library is full"}
        check = run_python(snap, code + f"\nassert callable({name})\nresult = 'ok'")
        if check.get("result") != "ok":
            return {"error": f"function didn't define cleanly in the sandbox: {check.get('error')}"}
        self.saved_dir.mkdir(parents=True, exist_ok=True)
        (self.saved_dir / f"{name}.py").write_text(code.rstrip() + "\n")
        (self.saved_dir / f"{name}.json").write_text(json.dumps(
            {"race_id": getattr(snap, "race_id", None), "lap": getattr(snap, "lap", None), "session": self.session}))
        return {"saved": name, "library_size": len(self.functions())}
