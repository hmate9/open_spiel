"""FastAPI app for the local Dune: Imperium web UI."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from open_spiel.python.examples.dune_imperium_web import catalog
from open_spiel.python.examples.dune_imperium_web.session import SessionStore
from open_spiel.python.examples.dune_imperium_web.ui_model import build_session_view


STATIC_DIR = Path(__file__).resolve().parent / "static"


class CreateSessionRequest(BaseModel):
  human_seat: int = Field(ge=0, le=2)
  ai_specs: list[str] = Field(min_length=3, max_length=3)
  seed: int | None = None


class ApplyActionRequest(BaseModel):
  action_id: int


def create_app(bot_config_path: str | None = None) -> FastAPI:
  app = FastAPI(title="Dune Imperium Local Web App")
  bot_registry = catalog.load_bot_registry(bot_config_path)
  session_store = SessionStore(bot_registry)
  board_catalog = catalog.board_catalog_payload()
  bot_payloads = session_store.available_bot_payloads()

  app.state.session_store = session_store
  app.state.board_catalog = board_catalog
  app.state.bot_payloads = bot_payloads

  app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

  @app.get("/")
  def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

  @app.get("/favicon.ico")
  def favicon() -> Response:
    return Response(status_code=204)

  @app.get("/api/catalog")
  def get_catalog() -> dict:
    return {
        "board": app.state.board_catalog,
        "bots": app.state.bot_payloads,
    }

  @app.post("/api/sessions")
  def create_session(request: CreateSessionRequest) -> dict:
    try:
      session = app.state.session_store.create_session(
          human_seat=request.human_seat,
          ai_specs=request.ai_specs,
          seed=request.seed if request.seed is not None else random.randint(1, 1_000_000),
      )
    except ValueError as exc:
      raise HTTPException(status_code=400, detail=str(exc)) from exc
    return build_session_view(session, bot_payloads=app.state.bot_payloads)

  @app.get("/api/sessions/{session_id}")
  def get_session(session_id: str) -> dict:
    try:
      session = app.state.session_store.get(session_id)
    except KeyError as exc:
      raise HTTPException(status_code=404, detail=str(exc)) from exc
    return build_session_view(session, bot_payloads=app.state.bot_payloads)

  @app.post("/api/sessions/{session_id}/actions")
  def apply_action(session_id: str, request: ApplyActionRequest) -> dict:
    try:
      session = app.state.session_store.apply_human_action(
          session_id, int(request.action_id)
      )
    except KeyError as exc:
      raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
      raise HTTPException(status_code=400, detail=str(exc)) from exc
    return build_session_view(session, bot_payloads=app.state.bot_payloads)

  @app.post("/api/sessions/{session_id}/reset")
  def reset_session(session_id: str) -> dict:
    try:
      session = app.state.session_store.reset(session_id)
    except KeyError as exc:
      raise HTTPException(status_code=404, detail=str(exc)) from exc
    return build_session_view(session, bot_payloads=app.state.bot_payloads)

  return app


def main() -> None:
  parser = argparse.ArgumentParser(description="Run the local Dune Imperium web app.")
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8000)
  parser.add_argument(
      "--bot-config",
      default=None,
      help="Optional JSON file describing extra checkpoint-backed bots.",
  )
  args = parser.parse_args()
  uvicorn.run(
      create_app(args.bot_config),
      host=args.host,
      port=args.port,
      log_level="info",
  )


if __name__ == "__main__":
  main()
