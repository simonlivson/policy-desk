"""Run from repo root: python -m tests.check_ui (Streamlit AppTest + local HTTP API)."""
from pathlib import Path
import socket
import tempfile
from threading import Thread
from time import sleep
import os

from streamlit.testing.v1 import AppTest
import uvicorn

from policy_desk.api import create_app


def check():
    host = "127.0.0.1"
    sock = socket.socket()
    sock.bind((host, 0))
    port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as d:
        mode = os.environ.get("POLICY_DESK_MODE", "offline")
        os.environ["POLICY_API"] = f"http://{host}:{port}"
        api = create_app(Path(d) / "test.sqlite3", mode)
        server = uvicorn.Server(uvicorn.Config(api, log_level="warning"))
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                sleep(.05)
            assert server.started, "Local server did not start"
            page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "policy_desk" / "ui.py"), default_timeout=30).run()
            assert not page.exception, page.exception
            button = next(b for b in page.button if b.label == "Search & summarize")
            button.click().run()
            assert not page.exception, page.exception
            assert any("7 calendar days" in t.value for t in page.text), page.text
            assert any("support.txt" in x.label for x in page.expander), page.expander
            page.text_area[0].set_value("Do you offer a student discount?")
            next(b for b in page.button if b.label == "Search & summarize").click().run()
            assert any("enough evidence" in w.value for w in page.warning), page.warning
            print(f"Streamlit AppTest → real local FastAPI ({mode}): damage, cited source, abstention passed")
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    check()
