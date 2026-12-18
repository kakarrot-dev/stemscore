"""让已知曲目的本地听辨页跟随 Spotify 桌面客户端，仅交换播放状态和控制命令。"""
import json
import re
import shutil
import select
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if len(sys.argv) < 2:
    sys.exit("请指定本机生成的听辨页。")
PAGE = Path(sys.argv[1]).resolve()
SCRIPT = Path(__file__).with_suffix('.js')
if not PAGE.is_file() or PAGE.suffix != '.html':
    sys.exit("找不到听辨页。")
with PAGE.open('rb') as src:
    prefix = src.read(65536)
    # 只接受当前生成器的元数据行。曲目标识限制为 22 位英文或数字。
    src.seek(0)
    for line in iter(lambda: src.readline(8 << 20), b''):
        if line.startswith(b'const data=') and line.rstrip().endswith(b';'):
            track = json.loads(line.rstrip()[11:-1]).get('spotifyId')
            break
        if src.tell() > 65536:
            sys.exit("听辨页格式不匹配。")
    else:
        sys.exit("缺少听辨页元数据。")
if not isinstance(track, str) or not re.fullmatch(r'[A-Za-z0-9]{22}', track) or b'</head>' not in prefix:
    sys.exit("该听辨工程未设置有效的 Spotify 曲目标识。")
HOST = '127.0.0.1:18788'
ORIGIN = 'http://' + HOST

# 复用一个 macOS 自动化进程。仅传递校验后的指令，不拼接脚本。
JXA = r"""
ObjC.import('Foundation')
const uri = 'spotify:track:__TRACK__'
const idle = {ok:true, match:false, playing:false, position:0, duration:0}
const error = message => ({ok:false, error:message})
function matches(app) {
    try { return app.currentTrack.id() === uri }
    catch (e) {
        if (e.errorNumber === -1728) return false
        throw e
    }
}
function read(app) {
    if (!matches(app)) return idle
    return {ok:true, match:true, playing:app.playerState() === 'playing',
            duration:app.currentTrack.duration()/1000, position:app.playerPosition()}
}
function handle({action, position}) {
    const app = Application('Spotify')
    if (!app.running()) {
        if (action !== 'play') return idle
        app.launch()
        delay(1)
    }
    if (action === 'state') return read(app)
    if (!matches(app)) {
        if (action !== 'play') return idle
        app.playTrack(uri)
        for (let n=0; n<40 && !matches(app); n++) delay(.12)
        if (!matches(app)) return error('请在 Spotify 中确认已登录，并播放当前曲目')
    } else if (action === 'pause') {
        app.pause()
    } else if (action === 'play' && app.playerState() !== 'playing') {
        app.play()
    }
    if (position != null) {
        const end = app.currentTrack.duration()/1000
        if (!matches(app)) return error('Spotify 已切换歌曲')
        position = Math.min(position, Math.max(0, end - .1))
        app.playerPosition = position
    }
    // Spotify 接收控制后，状态可能要到下一帧才会改变。
    for (let n=0; n<10; n++) {
        delay(.08)
        const state = read(app)
        if (!state.match) return error('Spotify 已切换歌曲')
        if (action !== 'seek' && state.playing !== (action === 'play')) continue
        if (position == null || Math.abs(state.position - position) < 1.5) return state
    }
    return error('Spotify 暂未响应，请检查播放器')
}
const input = $.NSFileHandle.fileHandleWithStandardInput
const output = $.NSFileHandle.fileHandleWithStandardOutput
while (true) {
    const data = input.availableData
    if (Number(data.length) === 0) break
    let result
    try {
        result = handle(JSON.parse(ObjC.unwrap($.NSString.alloc.initWithDataEncoding(data, $.NSUTF8StringEncoding))))
    } catch (e) {
        result = error(e.errorNumber === -1743
          ? '请在系统设置的隐私与安全性 → 自动化中允许终端控制 Spotify'
          : '无法连接 Spotify，请检查桌面客户端和自动化权限')
    }
    output.writeData($(JSON.stringify(result)+'\n').dataUsingEncoding($.NSUTF8StringEncoding))
}
""".replace("__TRACK__", track)

lock = threading.Lock()
worker = None

def spotify(action='state', position=None):
    global worker
    with lock:
        if worker is None or worker.poll() is not None:
            worker = subprocess.Popen(['/usr/bin/osascript', '-l', 'JavaScript', '-e', JXA],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            message = json.dumps(dict(action=action, position=position))
            worker.stdin.write(message.encode() + b'\n')
            worker.stdin.flush()
            if not select.select([worker.stdout], [], [], 15)[0]:
                raise TimeoutError
            return json.loads(worker.stdout.readline())
        except (OSError, ValueError):
            worker.kill()
            worker.wait()
            return dict(ok=False, error='Spotify 连接超时，请确认自动化权限后重试')

class Handler(BaseHTTPRequestHandler):
    timeout = 10
    def log_message(self, *args):
        pass

    def headers_for(self, kind, size, status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()

    def reply(self, value, status=200):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.headers_for('application/json', len(data), status)
        self.wfile.write(data)

    def page(self):
        script = b'<script src="/spotify.js" defer></script>'
        with PAGE.open('rb') as source:
            start = source.read(65536)
            self.headers_for('text/html', PAGE.stat().st_size + len(script))
            self.wfile.write(start.replace(b'</head>', script + b'</head>', 1))
            shutil.copyfileobj(source, self.wfile)

    def do_GET(self):
        if self.headers.get('Host') != HOST or self.headers.get('Origin', ORIGIN) != ORIGIN:
            return self.reply(dict(ok=False, error='仅限本机访问'), 403)
        if self.path == '/':
            return self.page()
        if self.path == '/spotify.js':
            code = SCRIPT.read_bytes()
            self.headers_for('text/javascript', len(code))
            self.wfile.write(code)
            return
        if self.path == '/api/state':
            return self.reply(spotify())
        self.reply(dict(ok=False, error='路径不存在'), 404)

    def do_POST(self):
        if self.headers.get('Host') != HOST or self.headers.get('Origin') != ORIGIN:
            return self.reply(dict(ok=False, error='仅限本机页面操作'), 403)
        if self.path != '/api/control':
            return self.reply(dict(ok=False, error='路径不存在'), 404)
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if self.headers.get_content_type() != 'application/json' or not 0 < size <= 512:
                raise ValueError
            params = json.loads(self.rfile.read(size))
            if not isinstance(params, dict) or params.keys() - {'action', 'position'}:
                raise ValueError
            action, pos = params.get('action'), params.get('position')
            if action not in ('play', 'pause', 'seek') or (action == 'seek' and pos is None):
                raise ValueError
            if pos is not None and (action == 'pause' or type(pos) not in (int, float) or not 0 <= pos <= 1200):
                raise ValueError
        except ValueError:
            return self.reply(dict(ok=False, error='无效的控制参数'), 400)
        self.reply(spotify(action, pos))

try:
    server = ThreadingHTTPServer(('127.0.0.1', 18788), Handler)
except OSError:
    sys.exit('无法使用端口 18788。如果已经启动，请打开 ' + ORIGIN)
print('原曲对照 · Spotify 同步    ' + ORIGIN + '\n请保留本窗口。按 Ctrl+C 结束同步。', flush=True)
with server:
    if '--no-open' not in sys.argv[2:]:
        subprocess.run(['/usr/bin/open', ORIGIN + '/'])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已结束同步。')
    finally:
        if worker is not None:
            worker.terminate()
            worker.wait()
