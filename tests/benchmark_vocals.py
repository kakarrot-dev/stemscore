"""比较同一混音的首级人声分离。默认用 macOS 本地合成语音和已知乐器，不代表真实歌声。

也可提供 --vocals 和 --backing 两个同起点、等长的独立参考文件。
只比较 Demucs 加伴奏清理和 Mega 53 总人声头，不运行第二轮乐器分离及尾音校正。
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import multiprocessing
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import split


def references(voice_path, backing_path, scratch):
    voice = split.read(voice_path, scratch).numpy()
    if backing_path is not None:
        backing = split.read(backing_path, scratch).numpy()
        if voice.shape != backing.shape:
            raise ValueError('人声和伴奏须从同一点开始，解码后采样数一致。')
        return {'人声': voice, '伴奏': backing}

    from benchmark_score import synthesize

    # 固定谐波的导唱在两个模型上都容易被当作乐器，改用同一份本地合成语音。
    _, stems, _ = synthesize()
    n = stems['drums'].shape[1]
    speech = np.zeros((2, n), dtype='f')
    length = min(n, voice.shape[1])
    speech[:, :length] = voice[:, :length]
    speech *= .055 / speech.std()
    return {'语音': speech, **{split.labels[k]: stems[k] for k in ('guitar', 'piano', 'bass', 'drums')}}


def dot(x, y):
    return np.einsum('ij,ij->', x, y, dtype=np.float64)


def measure(refs, vocals, backing):
    """按同一组参考联合拟合两路的同相增益。波形信噪比另计失真和错位。"""
    voice, *music = refs.values()
    if any(x.shape != voice.shape or not np.isfinite(x).all() for x in (*refs.values(), vocals, backing)):
        raise ValueError('参考与估计须等长且采样有效。')

    gram = np.array([[dot(x, y) for y in refs.values()] for x in refs.values()])
    norms = np.sqrt(gram.diagonal())
    if not norms.all() or np.linalg.cond(gram / np.outer(norms, norms)) > 1e6:
        raise ValueError('参考轨静音或彼此过于相似，无法区分串音。')
    cross = [[dot(x, vocals), dot(x, backing)] for x in refs.values()]
    gains = np.linalg.solve(gram, cross)

    def snr(reference, estimate):
        error = reference - estimate
        power = dot(error, error)
        return 10 * np.log10(dot(reference, reference) / power) if power else np.inf

    accompaniment = sum(music)
    remix = (vocals + backing) - (voice + accompaniment)
    return dict(vocal_snr=snr(voice, vocals), backing_snr=snr(accompaniment, backing),
                gains=dict(zip(refs, gains)), peak=float(np.abs(remix).max()),
                rms=float(np.sqrt(dot(remix, remix) / remix.size)))


def benchmark(method, voice_path, backing_path):
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        refs = references(voice_path, backing_path, scratch)
        voice, *music = refs.values()
        mix = voice + sum(music)
        audio = torch.from_numpy(mix)
        start = time.perf_counter()
        if method == 'Demucs':
            with contextlib.redirect_stdout(sys.stderr):
                parts = split.separate(audio)
            backing = split.clean_accompaniment(parts, split.SR)
            del parts
            vocals = mix - backing
        else:
            estimates = split.extract_candidates(audio, split.ROOT/'model', scratch,
                                                  lambda *_: None, reference=True)
            vocals = estimates.get('vocal')
            if vocals is None:
                print('Mega 53 总人声未达到候选门限，按静音计。', file=sys.stderr)
                vocals = np.zeros_like(mix)
            backing = mix - vocals
        elapsed = time.perf_counter() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mib = peak / (2**20 if sys.platform == 'darwin' else 1024)
        return measure(refs, vocals, backing), elapsed, mib, mix.shape[1] / split.SR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vocals', type=Path, help='独立总人声录音')
    parser.add_argument('--backing', type=Path, help='对应伴奏录音')
    args = parser.parse_args()
    if (args.vocals is None) != (args.backing is None):
        parser.error('--vocals 和 --backing 须一起使用')

    with tempfile.TemporaryDirectory() as folder:
        if args.vocals is None:
            print('合成语音和合成乐器，仅用于回归，不能推断真实歌曲分离质量。')
            args.vocals = Path(folder)/'speech.aiff'
            try:
                subprocess.run(['/usr/bin/say', '-v', 'Samantha', '-r', '155', '-o', str(args.vocals),
                                'Take a breath. Let the music fill the room.'], check=True)
            except (OSError, subprocess.CalledProcessError) as error:
                parser.error(f'本地语音合成失败，可用 --vocals 和 --backing 指定参考文件。{error}')
        print('耗时含模型校验、加载和首级分离。峰值 RSS 包含各自独立进程的运行环境和参考录音。')
        print('联合拟合的本轨增益以 1 为准，串到另一轨的同相增益以 0 为准，均不代表听感。')
        for method in ('Demucs', 'Mega 53'):
            # 进程各自启动，避免把前一个模型的历史内存峰值算给后一个。
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
                result = pool.submit(benchmark, method, args.vocals, args.backing)
                try:
                    stats, elapsed, mib, length = result.result()
                except (OSError, ValueError) as error:
                    parser.error(str(error))
            print(f'\n{method}   片段 {length:.2f} 秒   耗时 {elapsed:.2f} 秒   峰值 RSS {mib:.0f} MiB')
            print(f'波形信噪比   人声 {stats["vocal_snr"]:.2f} dB   伴奏 {stats["backing_snr"]:.2f} dB')
            print(f'浮点回混误差   最大 {stats["peak"]:.3g}   RMS {stats["rms"]:.3g}')
            for i, (name, gains) in enumerate(stats['gains'].items()):
                kept, leaked = gains if i == 0 else gains[::-1]
                print(f'{name}   本轨 {kept:.4f}   串入{"伴奏" if i == 0 else "人声"} {leaked:.4f}')


if __name__ == '__main__':
    main()
