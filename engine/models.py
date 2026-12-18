"""只下载并验证推理模型与许可，运行分轨时无需联网。"""
from pathlib import Path
import hashlib
import io
import http.client
import time
import urllib.request
import zipfile

MODEL_DIR = Path(__file__).resolve().parent / 'model'
DEMUCS = '5c90dfd2-34c22ccb.th'
DEMUCS_SHA = '34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd'
PITCH_SHA = '2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec'
WHEEL = ('https://files.pythonhosted.org/packages/99/0e/3a36d22562daeb0ae3c78ac78da3f8dba96543c5576ed57d4acb8ddbab5b/'
         'basic_pitch-0.4.0-py2.py3-none-any.whl')
WHEEL_SHA = '738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0'


def check(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError('模型文件校验失败，已停止安装。')
    return data


def download(url, digest):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as src:
                return check(src.read(), digest)
        except (OSError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def install():
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / DEMUCS
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != DEMUCS_SHA:
        data = download('https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/' + DEMUCS, DEMUCS_SHA)
        path.write_bytes(data)
    with zipfile.ZipFile(io.BytesIO(download(WHEEL, WHEEL_SHA))) as wheel:
        data = wheel.read('basic_pitch/saved_models/icassp_2022/nmp.onnx')
        (MODEL_DIR / 'nmp.onnx').write_bytes(check(data, PITCH_SHA))
        for name in ['LICENSE', 'NOTICE']:
            (MODEL_DIR / ('BasicPitch-' + name)).write_bytes(wheel.read('basic_pitch-0.4.0.dist-info/' + name))
    print('Demucs 与 Basic Pitch 模型校验完成。')


if __name__ == '__main__':
    install()
