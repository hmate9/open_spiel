"""Optional browser smoke test for the Dune Imperium web UI.

This script is intentionally standalone so it can be run locally without
threading it into the default OpenSpiel Python test suite. It requires the
Playwright Python package plus a browser install.
"""

from __future__ import annotations

import socket
import threading
import time

try:
  from playwright.sync_api import sync_playwright
except ImportError as exc:  # pragma: no cover
  raise SystemExit(
      "Playwright is not installed. Run `python3 -m pip install playwright` "
      "and `python3 -m playwright install chromium` before using this smoke test."
  ) from exc

import uvicorn

from open_spiel.python.examples.dune_imperium_web.app import create_app


def _wait_for_port(host: str, port: int, timeout_seconds: float = 10.0) -> None:
  deadline = time.time() + timeout_seconds
  while time.time() < deadline:
    with socket.socket() as sock:
      sock.settimeout(0.2)
      if sock.connect_ex((host, port)) == 0:
        return
    time.sleep(0.1)
  raise TimeoutError(f"Timed out waiting for {host}:{port}")


def main() -> None:
  host = "127.0.0.1"
  port = 8765
  app = create_app()
  server = uvicorn.Server(
      uvicorn.Config(app, host=host, port=port, log_level="warning")
  )
  thread = threading.Thread(target=server.run, daemon=True)
  thread.start()
  _wait_for_port(host, port)

  try:
    with sync_playwright() as playwright:
      browser = playwright.chromium.launch()
      page = browser.new_page()
      page.goto(f"http://{host}:{port}")
      page.get_by_role("button", name="Start Match").click()
      page.wait_for_function(
          "() => !document.querySelector('#game-shell').classList.contains('is-hidden')"
      )
      page.wait_for_selector("#fallback-actions .action-button")
      page.locator("#fallback-actions .action-button").first.click()
      page.wait_for_timeout(400)
      log_count = page.locator(".log-entry").count()
      if log_count < 2:
        raise AssertionError("Expected at least two log entries after one move.")
      browser.close()
  finally:
    server.should_exit = True
    thread.join(timeout=5)


if __name__ == "__main__":
  main()
