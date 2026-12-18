"""下载并验证 Demucs 和 Mega 分离模型，运行分轨时无需联网。"""
from pathlib import Path
import argparse
import hashlib
import io
import http.client
import shutil
import tarfile
import time
import tempfile
import urllib.request
import zipfile

MODEL_DIR = Path(__file__).resolve().parent / 'model'
DEMUCS = '5c90dfd2-34c22ccb.th'
DEMUCS_SHA = '34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd'
PITCH_SHA = '2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec'
WHEEL = ('https://files.pythonhosted.org/packages/99/0e/3a36d22562daeb0ae3c78ac78da3f8dba96543c5576ed57d4acb8ddbab5b/'
         'basic_pitch-0.4.0-py2.py3-none-any.whl')
WHEEL_SHA = '738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0'
MEGA_BASE = ('https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/'
             'download/v1.0.21/mvsep_mega_model_bs_roformer_53_stems')
MEGA_SHA = 'c62820893bbf86d4e734f966bd142d9157cfc8bb8e79e9d8f9ea553f3ff3519f'
CONFIG_SHA = '7e198062a251587088adb91215a4f44ab59e67bd62fcc805cf54d6e7dfc51103'
BEAT_URL = 'https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt'
MU_REVISION = 'f32236969308476e01fd3aae67357de5feb05a2d'
SOUNDFONT = 'MuseScore_General_HQ.sf2'
SAMPLE_LICENSE = 'MuseScore_General_HQ_License.md'
SAMPLE_CREDITS = 'MuseScore_General_HQ_Sample_Sources.csv'
SAMPLE_FILES = {
    SOUNDFONT: '985680908c60c082919abdb27708b36726567ddc200b2bb55a62471c37e4fa07',
    SAMPLE_LICENSE: '025d2480da292732802c6915d00c20248dff774ca74d3ee7dd88dccea4652879',
    SAMPLE_CREDITS: 'aac97297420a9d56d7afb52c2247d4158fc5f8c27f972c6df346c9153d6e4c3e',
}


def verified(path, digest):
    if not path.is_file():
        return False
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest() == digest


def install_file(url, path, digest):
    if verified(path, digest):
        return
    print('下载并校验', path.name, flush=True)
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
        staged = Path(tmp) / path.name
        with urllib.request.urlopen(url, timeout=120) as source, staged.open('wb') as out:
            while block := source.read(1 << 20):
                out.write(block)
        if not verified(staged, digest):
            raise RuntimeError(f'{path.name} 校验失败，未替换原文件。')
        staged.replace(path)


def soundfont_ready(folder):
    return all(verified(folder / name, digest) for name, digest in SAMPLE_FILES.items())


def install_soundfont():
    if soundfont_ready(MODEL_DIR):
        return
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
        folder = Path(tmp)
        archive = folder / 'MuseScore_General_HQ.tar.xz'
        install_file('https://deb.debian.org/debian/pool/main/m/musescore-general-soundfont/'
                     'musescore-general-soundfont_0.2.1.orig.tar.xz', archive,
                     '0e481d40ac7114d6aef5bdcf7d0246829b8f8873de02049896cd120d8490bcae')
        with tarfile.open(archive, 'r|xz') as bundle:
            for member in bundle:
                name = Path(member.name).name
                if member.isfile() and name in SAMPLE_FILES:
                    with bundle.extractfile(member) as src, (folder / name).open('xb') as out:
                        shutil.copyfileobj(src, out)
        if not soundfont_ready(folder):
            raise RuntimeError('采样库或许可校验失败，未替换原文件。')
        for name in SAMPLE_FILES:
            (folder / name).replace(MODEL_DIR / name)


def install_muscriptor():
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError
    from score_models import MUSCRIPTOR_SHA
    dest = MODEL_DIR / 'muscriptor-medium' / 'model.safetensors'
    if verified(dest, MUSCRIPTOR_SHA):
        return
    with tempfile.TemporaryDirectory(dir=MODEL_DIR) as tmp:
        try:
            source = hf_hub_download('MuScriptor/muscriptor-medium', dest.name,
                                     revision=MU_REVISION, token=True, local_dir=tmp)
        except (GatedRepoError, LocalTokenNotFoundError) as error:
            raise SystemExit('请在 Hugging Face 接受 MuScriptor Medium 模型许可并用 hf auth login 登录。') from error
        if not verified(Path(source), MUSCRIPTOR_SHA):
            raise RuntimeError('MuScriptor 模型校验失败。')
        dest.parent.mkdir(exist_ok=True)
        Path(source).replace(dest)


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


def install_score():
    from score_models import BEAT_FILE, BEAT_SHA
    if not verified(MODEL_DIR / 'nmp.onnx', PITCH_SHA) or not all(
            (MODEL_DIR / ('BasicPitch-' + name)).is_file() for name in ('LICENSE', 'NOTICE')):
        with zipfile.ZipFile(io.BytesIO(download(WHEEL, WHEEL_SHA))) as wheel:
            data = wheel.read('basic_pitch/saved_models/icassp_2022/nmp.onnx')
            (MODEL_DIR / 'nmp.onnx').write_bytes(check(data, PITCH_SHA))
            for name in ['LICENSE', 'NOTICE']:
                (MODEL_DIR / ('BasicPitch-' + name)).write_bytes(wheel.read('basic_pitch-0.4.0.dist-info/' + name))
    install_file(BEAT_URL, MODEL_DIR / BEAT_FILE, BEAT_SHA)
    install_soundfont()


def install(muscriptor=False, *, score=False):
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / DEMUCS
    install_file('https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/' + DEMUCS, path, DEMUCS_SHA)
    install_file(MEGA_BASE + '.yaml', MODEL_DIR / 'mega.yaml', CONFIG_SHA)
    install_file(MEGA_BASE + '_v1.ckpt', MODEL_DIR / 'mega.ckpt', MEGA_SHA)
    if score or muscriptor:
        install_score()
    if muscriptor:
        install_muscriptor()
    print('本地模型校验完成。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score', action='store_true', help='额外安装转谱基准需要的模型和采样音源')
    parser.add_argument('--muscriptor', action='store_true', help='包含 --score 并安装已获授权的 MuScriptor Medium')
    args = parser.parse_args()
    install(muscriptor=args.muscriptor, score=args.score)
