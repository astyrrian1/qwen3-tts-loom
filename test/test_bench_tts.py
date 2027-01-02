"""bench_tts.raw_request against a local server: its SHA-256 must be that of the whole body."""
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import threading
import unittest

from bench_tts import load_presets, raw_request

PCM = os.urandom(3 * 76800 + 1234)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        if getattr(self.server, "truncate_eof", False):
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            part = PCM[:100]
            self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
            self.wfile.flush()
            self.close_connection = True
        elif getattr(self.server, "odd_chunks", False):
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for start, end in ((0, 5), (5, 8), (8, 13), (13, 16)):
                part = PCM[start:end]
                self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
        elif self.server.chunked:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for start in range(0, len(PCM), 76800):
                    part = PCM[start:start + 76800]
                    self.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
                self.wfile.write(b'0\r\nLoom-Request-Metrics: {"a": 1}\r\n\r\n')
            except (BrokenPipeError, ConnectionResetError):
                pass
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

    def test_cancel_after_first_chunk(self):
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            server.chunked = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            result = raw_request(
                f"http://127.0.0.1:{server.server_port}",
                {"input": "x"},
                cancel_after_first_chunk=True,
            )
            server.shutdown()
            self.assertTrue(result["cancelled"])
            self.assertEqual(result["chunk_count"], 1)
            self.assertEqual(result["frames"], 76800 // 2)

    def test_load_presets_includes_q4_variants(self):
        presets = load_presets()
        self.assertGreaterEqual(len(presets), 13)
        for name in ("base-q4", "custom-q4", "base-q4-c16", "base-q4-c16-p4"):
            self.assertIn(name, presets)

    def test_chunked_eof_raises_instead_of_spinning(self):
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            server.chunked = True
            server.truncate_eof = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with self.assertRaises(RuntimeError):
                    raw_request(f"http://127.0.0.1:{server.server_port}", {"input": "x"}, timeout=5)
            finally:
                server.shutdown()

    def test_chunked_odd_byte_boundaries_preserve_frame_count(self):
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            server.chunked = True
            server.odd_chunks = True
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                result = raw_request(f"http://127.0.0.1:{server.server_port}", {"input": "x"})
            finally:
                server.shutdown()
            self.assertEqual(result["pcm_sha256"], hashlib.sha256(PCM[:16]).hexdigest())
            self.assertEqual(result["frames"], 8)
            self.assertEqual(round(sum(result["chunk_audio_s"]) * 24000), 8)


if __name__ == "__main__":
    unittest.main()
