"""bench_tts.raw_request against a local server: its SHA-256 must be that of the whole body."""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import threading
import unittest

from bench_tts import raw_request

PCM = os.urandom(3 * 76800 + 1234)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        if self.server.chunked:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for start in range(0, len(PCM), 76800):
                part = PCM[start:start + 76800]
                self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
            self.wfile.write(b'0\r\nLoom-Request-Metrics: {"a": 1}\r\n\r\n')
        else:
            self.send_header("Content-Length", str(len(PCM)))
            self.end_headers()
            self.wfile.write(PCM)

    def log_message(self, *args):
        pass


class RawRequestTest(unittest.TestCase):
    def test_hash_covers_the_whole_body(self):
        for chunked in (True, False):
            with self.subTest(chunked=chunked), HTTPServer(("127.0.0.1", 0), Handler) as server:
                server.chunked = chunked
                threading.Thread(target=server.serve_forever, daemon=True).start()
                result = raw_request(f"http://127.0.0.1:{server.server_port}", {"input": "x"})
                server.shutdown()
                self.assertEqual(result["pcm_sha256"], hashlib.sha256(PCM).hexdigest())
                self.assertEqual(result["frames"], len(PCM) // 2)


if __name__ == "__main__":
    unittest.main()
