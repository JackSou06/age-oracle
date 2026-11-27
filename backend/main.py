from threading import RLock
from time import monotonic
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from .core import ROOT, Policy, QuestionBank
from .game import Game

app = FastAPI(title="Age Oracle", version="0.4.0")
bank = QuestionBank()
sessions, lock = {}, RLock()
TTL = 3600


class StartInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


def deployed_policy():
    from hashlib import sha256
    path = ROOT / "results/deployed_policy.json"
    if not path.exists():
        raise HTTPException(503, "尚未產生 BO 策略，請先完成離線最佳化。")
    artifact = json.loads(path.read_text())
    expected = sha256((ROOT / "data/questions.json").read_bytes()).hexdigest()
    if artifact["bank_sha256"] != expected or artifact["policy"]["max_questions"] != 40 or artifact["policy"]["threshold"] != .95:
        raise HTTPException(503, "BO 策略與題庫版本不符，請重新執行實驗。")
    return Policy(**artifact["policy"]), artifact


class UndoInput(BaseModel):
    version: int = Field(ge=0, strict=True)


class AnswerInput(BaseModel):
    question_id: str
    answer: Literal["yes", "no", "unknown"]
    version: int = Field(ge=0, strict=True)


def get_game(sid):
    game = sessions.get(sid)
    if game is None or monotonic()-game.created > TTL:
        sessions.pop(sid, None)
        raise HTTPException(404, "遊戲已過期，請重新開始。")
    return game


@app.get("/api/health")
def health():
    policy, artifact = deployed_policy()
    return {"status": "ok", "question_count": len(bank.questions), "model": bank.metadata,
            "policy": policy.to_dict(), "strategy_source": artifact["source"]}


@app.post("/api/game/start")
def start(body: StartInput):
    with lock:
        for sid in [sid for sid, g in sessions.items() if monotonic()-g.created > TTL]:
            del sessions[sid]
        if len(sessions) >= 1000:
            raise HTTPException(503, "遊戲數量已達上限。")
        policy, artifact = deployed_policy()
        game = Game(bank, policy, selection="adaptive")
        sessions[game.id] = game
        return game.state()


@app.get("/api/game/{sid}")
def current(sid: str):
    with lock:
        return get_game(sid).state()


@app.post("/api/game/{sid}/answer")
def answer(sid: str, body: AnswerInput):
    with lock:
        game = get_game(sid)
        try:
            game.answer(body.question_id, body.answer, body.version)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return game.state()


@app.get("/api/game/{sid}/result")
def result(sid: str):
    with lock:
        game = get_game(sid)
        if not game.reason:
            raise HTTPException(409, "遊戲尚未結束。")
        return game.state()


@app.post("/api/game/{sid}/undo")
def undo(sid: str, body: UndoInput):
    with lock:
        game = get_game(sid)
        try:
            game.undo(body.version)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return game.state()


@app.get("/api/experiments/results")
def results():
    path = ROOT / "results/benchmark.json"
    return json.loads(path.read_text()) if path.exists() else {"status": "not_run"}


dist = ROOT / "frontend/dist"
if dist.exists():
    app.mount("/assets", StaticFiles(directory=dist/"assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(dist/"index.html")
