
from __future__ import annotations

import io
import os
import sys
import json
import uuid
import time
import shutil
import tempfile
import threading
import traceback
import contextlib
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────────────────────
# Path setup — make the pipeline importable regardless of CWD
# ──────────────────────────────────────────────────────────────────────────────

WEBAPP_DIR  = Path(__file__).resolve().parent
PROJECT_DIR = WEBAPP_DIR.parent  # github_to_classifier/

for candidate in (PROJECT_DIR, PROJECT_DIR / "project_to_team"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import main as classifier_main                                  # type: ignore
from team_formation import (                                    # type: ignore
    load_pool_from_features,
    form_team,
    explain_team,
    KNOWN_DOMAINS,
    ROLES,
)
from team_formation.search import _min_team_size                # type: ignore


try:
    import project_to_team as p2t_module                        # type: ignore
    P2T_AVAILABLE = True
except Exception as e:                                          # pragma: no cover
    p2t_module = None
    P2T_AVAILABLE = False
    P2T_IMPORT_ERROR = str(e)


POOL_DIR = PROJECT_DIR / "output_features"
POOL_DIR.mkdir(exist_ok=True)




class Job:
    __slots__ = ("id", "kind", "status", "progress", "log",
                 "result", "error", "created_at", "finished_at")

    def __init__(self, kind: str) -> None:
        self.id          = uuid.uuid4().hex[:12]
        self.kind        = kind
        self.status      = "pending"     # pending | running | done | error
        self.progress    = ""            # human-readable status line
        self.log: list[str] = []         # captured stdout from the pipeline
        self.result: Any = None
        self.error: Optional[str] = None
        self.created_at  = time.time()
        self.finished_at: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "id":          self.id,
            "kind":        self.kind,
            "status":      self.status,
            "progress":    self.progress,
            "log":         self.log[-200:],   # cap to last 200 lines
            "result":      self.result,
            "error":       self.error,
            "created_at":  self.created_at,
            "finished_at": self.finished_at,
            "elapsed":     (self.finished_at or time.time()) - self.created_at,
        }


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


class _ProgressCapture(io.TextIOBase):

    def __init__(self, job: Job, real: Any) -> None:
        self.job  = job
        self.real = real
        self._buf = ""

    def write(self, s: str) -> int:                             # type: ignore[override]
        self.real.write(s)
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = _strip_ansi(line).rstrip()
            if line:
                self.job.log.append(line)
                self.job.progress = line
        return len(s)

    def flush(self) -> None:                                     # type: ignore[override]
        self.real.flush()


_ANSI_RE = None
def _strip_ansi(s: str) -> str:
    global _ANSI_RE
    if _ANSI_RE is None:
        import re
        _ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")
    return _ANSI_RE.sub("", s)


def _run_in_thread(job: Job, fn, *args, **kwargs) -> None:
    """Execute `fn` in the current thread, redirecting stdout into the Job log."""
    job.status = "running"
    capture = _ProgressCapture(job, sys.stdout)
    try:
        with contextlib.redirect_stdout(capture):
            job.result = fn(*args, **kwargs)
        job.status = "done"
    except SystemExit as e:
        # The CLI uses sys.exit() liberally — surface as an error, don't kill the server.
        job.status = "error"
        job.error  = f"Pipeline exited: {e}"
    except Exception as e:
        job.status = "error"
        job.error  = f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"
    finally:
        job.finished_at = time.time()


def _start_job(kind: str, fn, *args, **kwargs) -> Job:
    job = Job(kind)
    with JOBS_LOCK:
        JOBS[job.id] = job
    threading.Thread(
        target=_run_in_thread,
        args=(job, fn, *args),
        kwargs=kwargs,
        daemon=True,
    ).start()
    return job




def serialise_developer(dev) -> dict:
    domain_scores = dev.features.get("domain_scores", {}) if dev.features else {}
    return {
        "name":          dev.name,
        "probs":         {k: float(v) for k, v in dev.probs.items()},
        "domain_scores": {k: float(v) for k, v in domain_scores.items()},
    }


def serialise_team(team) -> dict:
    return {
        "members":           [serialise_developer(d) for d in team.members],
        "coverage":          {k: float(v) for k, v in team.coverage.items()},
        "adjusted_coverage": {k: float(v) for k, v in team.adjusted_coverage.items()},
        "team_score":        float(team.team_score),
        "weakest_role":      [team.weakest_role[0], float(team.weakest_role[1])],
        "gaps":              list(team.gaps),
        "skill_preferences": dict(team.skill_preferences or {}),
        "affinities":        {
            n: {r: float(v) for r, v in roles.items()}
            for n, roles in (team.affinities or {}).items()
        },
        "project_domain":    team.project_domain or "",
       "domain_affinities": {
    k: (None if v is None else float(v))
    for k, v in (team.domain_affinities or {}).items()
},
"is_viable": team.is_viable(),
    }


def serialise_explanation(exp) -> dict:
    return {
        "name":              exp.developer.name,
        "marginal_drops":    {k: float(v) for k, v in exp.marginal_drops.items()},
        "primary_role":      exp.primary_role,
        "score_without":     float(exp.score_without),
        "score_drop":        float(exp.score_drop),
        "best_replacement":  exp.best_replacement,
        "replacement_score": float(exp.replacement_score),
        "is_replaceable":    bool(exp.is_replaceable),
    }



class FormTeamRequest(BaseModel):
    project_description: Optional[str] = Field(
        default=None,
        description="Plain English. If provided, an LLM extracts roles + domain."
    )
    requirements: Optional[dict[str, int]] = Field(
        default=None,
        description="Manual requirements like {'Backend': 1, 'Frontend': 1}. "
                    "If set, skips the LLM step."
    )
    domain: Optional[str] = Field(default=None,
                                  description="Override the LLM-detected domain.")
    skill_preferences: Optional[dict[str, list[str]]] = Field(default=None)
    top_k: int = Field(default=3, ge=1, le=10)
    explain: bool = True
    min_confidence: float = Field(default=0.40, ge=0.0, le=1.0)
    model: Optional[str] = None




app = FastAPI(
    title="GitHub → Roles → Team",
    description="Web UI embedding the full classification + team formation pipeline.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_static_dir = WEBAPP_DIR / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "github_token":   bool(os.environ.get("GITHUB_TOKEN") or
                                getattr(classifier_main, "GITHUB_TOKEN", None)),
        "p2t_available":  P2T_AVAILABLE,
        "p2t_error":      None if P2T_AVAILABLE else P2T_IMPORT_ERROR,
        "pool_size":      _count_pool(),
        "pool_dir":       str(POOL_DIR),
        "roles":          ROLES,
        "known_domains":  sorted(KNOWN_DOMAINS),
    }




@app.post("/api/classify")
async def classify(
    url:          Optional[str] = Form(default=None, alias="github_profile_url"),
    save_to_pool: bool          = Form(default=False),
    cv_only:      bool          = Form(default=False),
    cv:           Optional[UploadFile] = File(default=None),
) -> dict:
    if not url and not cv_only:
        raise HTTPException(400, "Provide a GitHub URL, or set cv_only=true with a CV file.")
    if cv_only and not cv:
        raise HTTPException(400, "cv_only requires a CV file upload.")

    cv_path = None
    if cv is not None:
        suffix = Path(cv.filename or "cv").suffix or ".pdf"
        fd, cv_path = tempfile.mkstemp(suffix=suffix, prefix="cv_")
        with os.fdopen(fd, "wb") as f:
            shutil.copyfileobj(cv.file, f)

    orig_cv_name = cv.filename if cv is not None else None

    def _run() -> dict:
        try:
            predicted, probs, features = classifier_main.run(
                target_url=url,
                save_json=save_to_pool,
                cv_path=cv_path,
                cv_only=cv_only,
            )

            if save_to_pool and cv_only and cv_path:
                tmp_label  = Path(cv_path).stem                     # cv_a1b2c3d4
                orig_label = Path(orig_cv_name or "cv").stem        # alice_resume
                tmp_json   = POOL_DIR / f"{tmp_label}_features.json"
                orig_json  = POOL_DIR / f"{orig_label}_features.json"
                if tmp_json.exists() and tmp_json != orig_json:
                    if orig_json.exists():
                        orig_json.unlink()                          # overwrite if re-uploading
                    tmp_json.rename(orig_json)
                    print(f"  Renamed pool entry: {tmp_json.name} → {orig_json.name}", flush=True)

            domain_scores = features.get("domain_scores", {}) if features else {}
            return {
                "url":           url,
                "predicted":     list(predicted),
                "probs":         {k: float(v) for k, v in probs.items()},
                "domain_scores": {k: float(v) for k, v in (domain_scores or {}).items()},
                "saved_to_pool": save_to_pool,
            }
        finally:
            if cv_path and os.path.exists(cv_path):
                try:
                    os.unlink(cv_path)
                except OSError:
                    pass

    job = _start_job("classify", _run)
    return {"job_id": job.id}



@app.post("/api/form-team")
def form_team_endpoint(req: FormTeamRequest) -> dict:
    if not req.project_description and not req.requirements:
        raise HTTPException(400, "Provide either project_description or requirements.")
    if req.project_description and not P2T_AVAILABLE:
        raise HTTPException(
            503,
            f"LLM blueprint flow unavailable: {P2T_IMPORT_ERROR}. "
            "Either configure SAIA_API_KEY in config.py, or send a manual "
            "`requirements` dict instead."
        )

    def _run() -> dict:
        if req.project_description:
            blueprint = p2t_module.generate_blueprint(
                req.project_description,
                model=req.model or _default_model(),
                debug=False,
            )
            requirements = {r["role"]: r["count"] for r in blueprint["roles"]}
            llm_domain   = blueprint.get("domain", "")
        else:
            requirements = dict(req.requirements or {})
            llm_domain   = ""
            blueprint    = {
                "team_size": sum(requirements.values()),
                "domain":    "",
                "roles":     [{"role": k, "count": v} for k, v in requirements.items()],
                "source":    "manual",
            }

        if not requirements:
            raise RuntimeError("No roles extracted — try a more specific description.")

        domain = (req.domain or llm_domain or "").strip().lower()
        if domain and domain not in KNOWN_DOMAINS:
            # Drop unknown domains rather than failing — same behaviour as CLI.
            domain = ""

        # ── Step 2: Load pool ─────────────────────────────────────
        print(f"\nLoading pool from '{POOL_DIR}' …", flush=True)
        pool = load_pool_from_features(str(POOL_DIR))
        if not pool:
            raise RuntimeError(
                f"Pool is empty. Add developers via the Pool tab "
                f"(or run extract_features_batch.py on existing JSONs)."
            )

        # ── Step 3: Form team ─────────────────────────────────────
        teams = form_team(
            pool,
            requirements=requirements,
            skill_preferences=req.skill_preferences or {},
            project_domain=domain,
            top_k=req.top_k,
            min_confidence=req.min_confidence,
        )

        # ── Step 4: Optional explanations for the best team only ──
        out_teams = []
        for i, team in enumerate(teams):
            entry = serialise_team(team)
            if req.explain and i == 0:
                exps = explain_team(team, pool)
                entry["explanations"] = [serialise_explanation(e) for e in exps]
                entry["risk_summary"] = _risk_summary(exps)
            out_teams.append(entry)

        return {
            "blueprint":    blueprint,
            "domain_used":  domain,
            "requirements": requirements,
            "pool_size":    len(pool),
            "teams":        out_teams,
        }

    job = _start_job("form_team", _run)
    return {"job_id": job.id}


def _default_model() -> str:
    try:
        from config import DEFAULT_MODEL                          # type: ignore
        return DEFAULT_MODEL
    except Exception:
        return "llama-3.3-70b-instruct"


def _risk_summary(explanations) -> dict:
    high, key, flex = [], [], []
    for e in explanations:
        if e.score_drop >= 0.10 and not e.is_replaceable:
            high.append(e.developer.name)
        elif e.score_drop >= 0.10:
            key.append(e.developer.name)
        else:
            flex.append(e.developer.name)
    return {"high_risk": high, "key_member": key, "flexible": flex}




@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job.to_dict()


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    with JOBS_LOCK:
        JOBS.pop(job_id, None)
    return {"ok": True}




@app.get("/api/pool")
def get_pool(detail: bool = False) -> dict:

    files = sorted(POOL_DIR.glob("*_features.json"))

    if not detail:
        out = []
        for f in files:
            try:
                with open(f) as fp:
                    data = json.load(fp)
            except Exception:
                continue
            domain_scores = data.get("domain_scores", {}) or {}
            out.append({
                "name":          f.stem.replace("_features", ""),
                "filename":      f.name,
                "mtime":         f.stat().st_mtime,
                "size_bytes":    f.stat().st_size,
                "domain_scores": {k: float(v) for k, v in domain_scores.items()},
                "feature_count": sum(1 for k in data if k != "domain_scores"),
            })
        return {"count": len(out), "developers": out}

    # Detailed view: run classifier on every profile.
    pool = load_pool_from_features(str(POOL_DIR))
    return {
        "count":      len(pool),
        "developers": [serialise_developer(d) for d in pool],
    }


@app.get("/api/pool/{name}")
def get_pool_member(name: str) -> dict:
    f = POOL_DIR / f"{name}_features.json"
    if not f.exists():
        raise HTTPException(404, f"No features for '{name}'")
    with open(f) as fp:
        data = json.load(fp)
    return {"name": name, "features": data}


@app.delete("/api/pool/{name}")
def delete_pool_member(name: str) -> dict:
    f = POOL_DIR / f"{name}_features.json"
    if not f.exists():
        raise HTTPException(404, f"No features for '{name}'")
    f.unlink()
    return {"ok": True, "deleted": name}


def _count_pool() -> int:
    return len(list(POOL_DIR.glob("*_features.json")))



@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)