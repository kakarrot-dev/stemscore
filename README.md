<div align="center">
  <img src=".github/assets/logo.png" width="80" alt="StemScore 多轨波形">
  <h1>StemScore</h1>
  <p>在 Mac 上把一首歌拆成可独听的声部，跟着波形核对音符，再把 FLAC 和 MIDI 导入编曲软件。</p>
  <a href="Changelog.md"><img src=".github/assets/changes.svg" alt="开发版 · 变更记录"></a>
  <a href="AGENTS.md"><img src=".github/assets/guide.svg" alt="开发指南"></a>
</div>

## 试听一首歌

打开「器乐分轨」，拖入一首可用于分析的本地歌曲。处理完成后，浏览器会打开「分轨试听.html」。点人声旁的「独听」跳到有声音的片段，再点钢琴旁的「＋」听两者如何配合。点波形定位，开启循环后可以反复听同一段。换歌时，回到应用点「解析下一首」。

支持单声道和立体声 WAV、FLAC、MP3、M4A、AIFF，最长 20 分钟。使用未加密的本地音频。安装依赖和模型时需要联网，分轨和试听在本机完成。项目不读取流媒体缓存。仓库只提供源码，首次使用请先构建应用。

## 在本机构建

需要 Apple Silicon、macOS 14.2 或更高版本、Xcode Command Line Tools、uv 和 Python 3.12。在仓库根目录运行以下命令。

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python engine/models.py
./macos/build.sh
open build/器乐分轨.app
```

模型安装脚本会验证 [Demucs](https://github.com/facebookresearch/demucs) 六声部模型和 [Basic Pitch](https://github.com/spotify/basic-pitch) 的 ONNX 模型。构建脚本将依赖和模型打包进应用，并记录本机 Python 解释器的位置。换电脑或移动解释器后，请重新构建。把应用放在有写入权限的目录。

## 读懂输出

结果保存在应用旁的「曲名 · 器乐分轨」目录。重名时会创建带序号的新目录。试听页内嵌分轨和谱面，可直接在新版 Chrome 中离线打开。长音频和多轨播放会占用较多内存。

| 文件 | 用途与边界 |
| --- | --- |
| 01–06 FLAC | 吉他、钢琴、贝斯、完整鼓组、其他伴奏、人声。人声保留输入录音中的演唱，可能混有和声、混响和串音。 |
| 07–09 FLAC | 从完整鼓组估算的底鼓、军鼓、镲片与高频打击乐。使用子轨时播放器会自动取消完整鼓组。 |
| 估算音符.mid | 吉他、钢琴、贝斯、人声的音高与时值，以及三类打击乐起音。MIDI 只记音符，听演唱请用 06 人声.flac。 |
| 解析.json | 声部强度、速度、调性、和弦候选和音符事件。证据不足时部分结果留空，未检出速度时 MIDI 按 120 BPM 换算时间。 |

所有 FLAC 都从同一起点开始，格式为 44.1 kHz、24 位立体声。导入编曲软件时先把前六轨对齐。每首歌都使用相同的六个模型类别，弱信号可能只是串音，多把吉他或多层人声可能在同一轨。想核对转位、滑音和密集和弦时，请先听分轨，再修订 MIDI。

## 命令行与听辨对照

从命令行处理本地音频时，替换第一行中的文件路径。命令会把结果放在 `results/` 下。

```sh
audio="/path/to/song.wav"
mkdir -p results
.venv/bin/python engine/split.py "$audio" results
```

如果已有手工制作的听辨工程，解压后将包含 `study.json`、等长的 44.1 kHz FLAC 和可选 `study.mid` 的目录交给打包器。它会在新目录生成对照页。工程格式示例见[打包测试](tests/test_pipeline.py)。

```sh
.venv/bin/python engine/study.py "/path/to/unpacked-study" results/study
```

在对照页点「载入本地分轨」，选择同一版本的 01–06 号 FLAC，也可以只选 `06 人声.flac`。先对齐起音，再点「录音人声 + 重建」或切换对照。正偏移会推迟录音。刷新后需重新载入。手工编排的轨数只属于该听辨工程。

### 可选的 Spotify 原曲对照

如果手工工程的 `study.json` 含有 `spotifyId`（22 位曲目标识），可在已登录 Spotify 桌面客户端的 Mac 上运行以下命令。

```sh
.venv/bin/python macos/spotify.py "results/study/分轨试听.html"
```

点「听 Spotify 原曲」会暂停本地音轨，由 Spotify 播放完整混音，页面跟随客户端的播放位置。点「回到分轨」会暂停原曲并从相近位置播放选中的本地音轨。位置可能受客户端延迟和歌曲版本影响。首次使用可能需要允许终端控制 Spotify。对照服务只监听本机 `127.0.0.1:18788`，用 Ctrl+C 关闭。它只传递播放指令和状态，不获取音频。请只打开自己生成的听辨页。

## 开发与验证

```sh
PYTHONPATH=engine .venv/bin/python -B -m unittest discover -s tests -v
```

测试需要已下载的模型。请先关闭对照服务，测试会短暂使用本机端口 18788。查看[开发指南](AGENTS.md)和[变更记录](Changelog.md)了解手工验收步骤和实现范围。

```text
stemscore/
├── .github/assets/    应用图标和仓库首页徽章
├── .gitignore         排除本地媒体、模型和生成文件
├── AGENTS.md          开发与验证约定
├── Changelog.md       功能变更记录
├── README.md          构建与使用指南
├── engine/            分轨、分析、转谱和试听模板
├── macos/             macOS 应用与构建脚本
├── requirements.txt   Python 环境的固定版本
└── tests/             合成音频与端到端测试
```
