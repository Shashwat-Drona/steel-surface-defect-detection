"""Exercise the real API with a temporary loopback port and no browser."""
import json
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen, Request

from server import app, uvicorn


def check(base):
    status = json.load(urlopen(base + "/status"))
    assert status["ready"] and len(status["classes"]) == 6
    data = urlopen(base + "/sample/" + status["samples"][0]).read()

    def inspect(body, query=""):
        req = Request(base + "/inspect" + query, data=body, headers={"Content-Type": "image/jpeg"})
        return json.load(urlopen(req, timeout=90))

    result = inspect(data)
    assert len(result["scores"]) == 6 and abs(sum(result["scores"]) - 1) < 1e-4
    assert result["cam"] and result["width"] == 200
    frame = inspect(data, "?frame=true&threshold=0.6")
    assert "scores" not in frame and all(box[4] >= .6 for box in frame["boxes"])
    for body, query in [(b"bad file", ""), (data, "?threshold=2")]:
        try:
            inspect(body, query)
        except HTTPError as error:
            assert error.code == 422
        else:
            raise AssertionError("Invalid input accepted")
    print("API passed: sample, classifier, Grad-CAM, frame detection and invalid requests.")


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            check(f"http://127.0.0.1:{port}/api")
        finally:
            server.should_exit = True
            thread.join(timeout=10)
