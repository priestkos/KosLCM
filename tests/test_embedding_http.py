"""Exercise the default transport without provider credentials or proxies."""
import threading
import time
import unittest
import urllib.request
from contextlib import contextmanager
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from hermes_lcm import embedding_provider as provider


@contextmanager
def endpoint(status, body, *, trickle=False, chunked=False):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{}')

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            if status == 302:
                self.send_response(302)
                self.send_header('Location', '/next')
                self.send_header('Content-Length', '9000000')  # truncated discarded body
                self.end_headers()
                return
            self.send_response(status)
            self.send_header('Retry-After', '2')
            if chunked:
                self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()  # No advertised length to trust.
            try:
                if trickle:
                    for byte in body:
                        self.wfile.write(bytes([byte]))
                        time.sleep(0.025)
                else:
                    self.wfile.write(body)
            except OSError:
                pass  # The reader can close early on overflow or timeout.

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        server.timeout = 2
        worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.03})
        worker.start()
        try:
            with patch('urllib.request.getproxies', return_value={}):
                yield f'http://127.0.0.1:{server.server_port}/api/embed'
        finally:
            server.shutdown()
            worker.join()


def post(url, timeout=2, **payload):
    return provider._default_http_transport(
        url=url, headers={}, payload=payload or {'input': ['one']}, timeout=timeout,
    )


class EmbeddingHttpTests(unittest.TestCase):
    def test_authenticated_retry_closes_oversize_error_before_second_post(self):
        error = BytesIO(b'x' * 70000)
        success = BytesIO(b'{"data":[{"index":0,"embedding":[1.0]}]}')
        calls = []

        def send(handler, request):
            headers = Message()
            headers['Retry-After'] = '0'
            if calls:
                self.assertTrue(error.closed)
                body, code = success, 200
            else:
                body, code = error, 429
            calls.append(code)
            response = urllib.response.addinfourl(body, headers, request.full_url, code)
            response.msg = 'fixture'
            return response

        with (
            patch.object(provider, '_voyage_api_key', return_value='fixture'),
            patch.object(urllib.request, 'getproxies', return_value={}),
            patch.object(urllib.request.HTTPSHandler, 'https_open', send),
            self.assertLogs(provider.logger, 'WARNING'),
        ):
            self.assertEqual(provider.VoyageProvider('voyage-3').embed_query('q'), [1.0])
        self.assertEqual(calls, [429, 200])
        self.assertTrue(success.closed)

    def test_blocked_open_is_bounded_and_late_response_is_isolated(self):
        release = threading.Event()
        late = BytesIO(b'late')
        fresh = BytesIO(b'fresh')
        workers = []

        def delayed_open(request, timeout):
            if request.full_url.endswith('/slow'):
                workers.append(threading.current_thread())
                release.wait(1)
                response = late
            else:
                response = fresh
            response.status = 200
            response.headers = {}
            return response

        with (
            patch.object(urllib.request, 'build_opener', return_value=SimpleNamespace(open=delayed_open)),
            patch.object(provider, '_HTTP_WORKER_SLOTS', threading.BoundedSemaphore(2)),
        ):
            try:
                start = time.monotonic()
                with self.assertRaises(TimeoutError):
                    post('http://127.0.0.1/slow', timeout=0.05)
                self.assertLess(time.monotonic() - start, 0.5)
                self.assertEqual(len(workers), 1)
                self.assertEqual(post('http://127.0.0.1/fast').body, b'fresh')
                with self.assertRaises(TimeoutError):
                    post('http://127.0.0.1/slow', timeout=0.05)
                with self.assertRaisesRegex(TimeoutError, 'capacity exhausted'):
                    post('http://127.0.0.1/slow', timeout=0.05)
                self.assertEqual(len(workers), 2)
            finally:
                release.set()
                for worker in workers:
                    if worker is not threading.current_thread():
                        worker.join(1)
        self.assertTrue(late.closed and fresh.closed)

    def test_open_time_is_charged_and_expired_response_closed(self):
        clock = SimpleNamespace(monotonic=lambda: now)
        now = 0
        response = BytesIO(b'late')
        response.status = 200
        response.headers = {}

        def delayed_open(request, timeout):
            nonlocal now
            now += timeout
            return response

        with patch.object(provider, 'time', clock), patch.object(
            urllib.request, 'build_opener', return_value=SimpleNamespace(open=delayed_open)
        ):
            with self.assertRaises(TimeoutError):
                post('http://127.0.0.1/')
        self.assertTrue(response.closed)

    def test_redirect_discards_body_without_buffering(self):
        with endpoint(302, b'') as url:
            self.assertEqual(post(url).body, b'{}')

    def test_normal_and_exact_limits(self):
        for status, size in [(200, 1024 * 1024), (429, 65536)]:
            body = b'x' * size
            with self.subTest(status=status), endpoint(status, body) as url:
                response = post(url)
                self.assertEqual(response.status, status)
                self.assertEqual(response.body, body)
                self.assertEqual(response.headers['Retry-After'], '2')

    def test_large_flat_and_context_batches_count_vectors_not_groups(self):
        body = b'x' * (1024 * 1024 + 1)
        for payload in [{'input': ['a'] * 9}, {'inputs': [['a'] * 5, ['b'] * 4]}]:
            with self.subTest(payload=payload), endpoint(200, body) as url:
                self.assertEqual(post(url, **payload).body, body)

    def test_oversize_success_rejected(self):
        with endpoint(200, b'x' * (1024 * 1024 + 1)) as url:
            with self.assertRaisesRegex(OSError, 'size limit'):
                post(url)

    def test_oversize_diagnostic_discarded_without_losing_retry_status(self):
        with endpoint(429, b'x' * 65537) as url:
            response = post(url)
            self.assertEqual(response.status, 429)
            self.assertEqual(response.headers['Retry-After'], '2')
            self.assertEqual(len(response.body), 0)

    def test_trickle_cannot_reset_attempt_timeout(self):
        # Even a single read1 can block on a slowly arriving chunk size line.
        for status, chunked in [(200, False), (503, False), (200, True), (503, True)]:
            body = b'0' * 40 + b'\r\n\r\n' if chunked else b'x' * 40
            with self.subTest(status=status, chunked=chunked), endpoint(
                status, body, trickle=True, chunked=chunked,
            ) as url:
                start = time.monotonic()
                if status == 200:
                    with self.assertRaises(TimeoutError):
                        post(url, timeout=0.2)
                else:
                    response = post(url, timeout=0.2)
                    self.assertEqual(response.status, status)
                    self.assertEqual(response.body, b'')
                self.assertLess(time.monotonic() - start, 0.65)
