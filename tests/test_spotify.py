"""验证本地对照服务的输入边界，不请求 Spotify 播放。"""
from http.client import HTTPConnection
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SERVER = Path(__file__).resolve().parents[1] / 'macos' / 'spotify.py'


class SpotifyBridgeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.page = Path(folder.name) / 'study.html'

    def save_page(self, track):
        metadata = json.dumps({'spotifyId': track})
        self.page.write_text(f'<html><head></head>\nconst data={metadata};\n</html>')

    def test_reject_bad_track(self):
        self.save_page("invalid'quote")
        result = subprocess.run([sys.executable, '-B', str(SERVER), str(self.page), '--no-open'],
                                timeout=5, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('未设置有效', result.stderr)

    def test_control_boundary(self):
        self.save_page('a' * 22)
        with subprocess.Popen([sys.executable, '-B', str(SERVER), str(self.page), '--no-open'],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as server:
            try:
                greeting = server.stdout.readline()
                if not greeting:
                    self.fail(server.stderr.read())
                self.assertIn('127.0.0.1:18788', greeting)

                def request(method, path, origin, body=None):
                    client = HTTPConnection('127.0.0.1', 18788, timeout=3)
                    try:
                        client.request(method, path, body=body, headers={
                            'Content-Type': 'application/json', 'Origin': origin})
                        response = client.getresponse()
                        return response.status, response.read()
                    finally:
                        client.close()

                origin = 'http://127.0.0.1:18788'
                status, html = request('GET', '/', origin)
                self.assertEqual(status, 200)
                self.assertIn(b'/spotify.js', html)
                self.assertEqual(request('GET', '/../../test', origin)[0], 404)
                self.assertEqual(request('POST', '/api/control', 'https://example.org', '{}')[0], 403)
                for params in [{'action': 'play', 'position': -1}, {'action': 'seek'}, {'action': 'other'}]:
                    self.assertEqual(request('POST', '/api/control', origin, json.dumps(params))[0], 400)
            finally:
                server.terminate()
