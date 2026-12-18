<div align="center">
  <img src=".github/assets/logo.png" width="80" alt="StemScore 多轨波形">
  <h1>StemScore</h1>
  <p>开源的 macOS 音乐分轨工具。可以独听乐器，也可以把底鼓和贝斯放在一起听。</p>
  <p>可用 <strong>Codex GPT-6.3 Astra</strong> 进行<a href="#用-codex-听辨编曲">编曲解析</a>，由 <strong>StemScore 本地引擎</strong> 负责分轨。</p>
  <p>
    <a href="Changelog.md"><img src=".github/assets/changes.svg" alt="v1.0.0 · 变更记录"></a>
    <a href="LICENSE"><img src=".github/assets/license.svg" alt="MIT 许可证"></a>
    <a href="AGENTS.md"><img src=".github/assets/guide.svg" alt="开发指南"></a>
  </p>
  <p><a href="#在本机构建">在本机构建</a> · <a href="#在同一段对比配器">对比配器</a> · <a href="#怎样试听鼓件">试听鼓件</a> · <a href="#分离与输出">分轨流程</a> · <a href="#参与贡献">参与贡献</a></p>
</div>

## 试听一首歌

打开「器乐分轨」，拖入一首本地歌曲，或点「选择歌曲…」。处理完成后会自动打开「分轨试听.html」。

### 周杰伦《夜曲》的编曲解析与分轨

- **Codex GPT-6.3 Astra 负责编曲解析**，将这版录音划分为 10 个段落，标注配器和声部关系，并推荐试听组合。
- **StemScore 本地引擎负责分轨**，从原曲中分离出 16 条可组合录音，并计算各轨在每个段落的活跃度。

下图是试听页在 01:26（副歌上）时的画面。「配器活跃度」和人声、吉他、鼓组、其他器乐四组已全部展开，键盘和贝斯各占一行。

[查看桌面原图（全部 10 列）](.github/assets/nocturne-mix.png) · [查看窄屏长图](.github/assets/nocturne-mix-narrow.png) · [跳到试听操作](#试听操作)

<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset=".github/assets/nocturne-mix-narrow.png">
    <img src=".github/assets/nocturne-mix.png" alt="《夜曲》原曲模式停在 01:26，展开配器活跃度和全部轨组，从主唱到未归类声音共 16 条波形">
  </picture>
</p>

### 试听操作

- 点「原曲」「人声」「伴奏」切换录音，播放中切换保留当前位置。
- 点「独听」只听一轨。勾选其他乐器加入组合，取消勾选移出，右侧滑块调整音量。
- 一组里有多条录音时，点组名展开或收起。勾选组名旁的复选框可加入整组，也可以整组独听或静音。收起不改变播放，解除静音后保留各轨音量。
- 点进度条或波形定位。点「较响片段」，从这条录音中连续约两秒内较响的位置独听。这是本机根据波形推荐的起点，可能包含串音。人声或伴奏太弱时，相应按钮不可用。
- 在波形上横向拖选，松开就从选区起点循环。拖选需要至少 4 像素且不少于 0.08 秒，长曲在窄屏上的选择精度较低。标注了段落的歌曲还可点「循环本段」。独听、切换组合、暂停和继续都保留循环。点「解除循环」或跳到选区外即可退出。

支持单声道和立体声 WAV、FLAC、MP3、M4A、AIFF，最长 20 分钟。只使用可读取、无加密的本地文件。安装模型需要联网，分轨和播放在本机完成。试听页已内嵌录音，可以单独复制到别处离线播放。

### 在同一段对比配器

展开「配器活跃度」，有听辨标注时默认按段落显示，没有标注时按时间显示。可在「区间」里切换时间间隔。窄屏上横向滚动表格可查看其他列。点列标题，保留当前组合并从该处播放。

以图中的《夜曲》为例，在「副歌上」一列点「贝斯」格，从 01:09.8 开始独听。点「循环本段」，把「点击单元格」切到「加入当前组合」，再点同一列的「底鼓」格，就能反复对比低音与鼓点。

每一格显示该区间的双声道 RMS 电平（dBFS）。定长区间由 0.25 秒短窗合并，段落按标注起止时间单独计算。颜色越亮，录音电平越高。拖动「显示下限」只改变显示，低于下限的格子仍能试听。串音、尾音和混响也会产生电平，判断乐器是否实际进入时需要复听。

图中「人声」组的听辨说明描述整条人声录音（`06 人声.flac`）。展开后可分别独听本次分出的主唱、和声人声和其余人声，点顶部「人声」可听完整组合。两条演唱缺少独立证据时，页面只保留一条人声。

### 怎样试听鼓件

展开「鼓组」，可以分别试听底鼓、军鼓、通鼓、踩镲和其他打击乐。下图在《夜曲》的 01:26 选择了推荐组合「底鼓 + 贝斯」。鼓组复选框中的横线表示只选中了部分鼓件。

<p align="center">
  <picture>
    <source media="(max-width: 600px)" srcset=".github/assets/nocturne-drums-narrow.png">
    <img src=".github/assets/nocturne-drums.png" alt="《夜曲》鼓组局部截图，贝斯和底鼓已勾选，军鼓、通鼓、踩镲和其他打击乐未勾选">
  </picture>
</p>

| 想听什么 | 操作 |
| --- | --- |
| 只听通鼓 | 点「通鼓」这一行的「独听」 |
| 底鼓配贝斯 | 独听底鼓，再勾选贝斯 |
| 去掉军鼓的伴奏 | 点「伴奏」，再取消勾选军鼓 |
| 整套鼓 | 点「鼓组」这一行的「独听」 |

不同录音能分出的乐器和轨数会有差异。鼓声清楚但难以区分鼓件时，页面会保留一条「架子鼓」。很弱的鼓声可能归入「微弱声部」。只有部分鼓件能辨认时，剩下的鼓声和混响会保留在「其他打击乐」里。

旧试听页保留原有录音，重新处理原曲后才能使用新分轨。

### 用 Codex 听辨编曲

可以先在 Codex 中指定 GPT-6.3 Astra 听原曲，按时间标注段落、人声、配器和声部关系，再由本机引擎分离录音。听辨在 Codex 会话中完成。应用和命令行只读取已生成的本地标注，不会自行上传音频或调用 GPT。

标注与原曲放在同一目录，文件名为原曲完整文件名加 `.听辨.json`，例如 `练习.wav.听辨.json`。拖入原曲时，应用会核对文件的 SHA-256，再把标注嵌入试听页。没有标注时照常分轨。换了录音版本须重新听辨。

- 点段落从该处播放，保留当前组合。点「听辨推荐」从标注位置独听，点「较响片段」可对照实测位置。两个位置相近时只显示听辨推荐。
- 点推荐组合在原位置切换，再勾选或取消任意单轨。仅显示所有指定声部都能匹配的组合。
- 「音色待核」表示从混音中难以确认乐器归属。标注中的 `vocals` 对应完整人声，拆分后在组名下展示说明。可分别用 `lead-vocal`、`back-vocal` 和 `vocal-remainder` 指向实际分出的子轨。听辨出的声部数无法确定原始工程的轨数。

<details>
<summary>听辨标注格式</summary>

标注为 UTF-8 JSON，最大 1 MiB。`source_sha256` 填原文件的 64 位小写 SHA-256。`sections` 从 0 秒开始，按起点严格递增。`tracks` 和 `mixes` 可省略。单轨标注使用试听页中的 `id`，`at` 为建议起听秒数。组合还可使用 `family`，如 `guitar` 包含该组的细分录音和余量。下例仅说明格式，实际内容需按当前录音填写。

```json
{
  "source_sha256": "替换为原曲文件的 SHA-256",
  "model": "GPT-6.3 Astra",
  "sections": [
    {"start": 0, "title": "前奏", "note": "先听低音与鼓点。"},
    {"start": 12.5, "title": "主歌", "note": "人声进入，吉他在句尾回应。"}
  ],
  "tracks": {"bass": {"at": 3, "note": "低音在底鼓之间延续。", "uncertain": false}},
  "mixes": [{"label": "人声 + 吉他", "tracks": ["vocals", "guitar"]}]
}
```

</details>

## 分离与输出

对于同时有人声和伴奏的歌曲，应用先分开两者，再从伴奏中识别乐器。校正串音与尾音后，应用在证据充分时从完整人声中分出主唱与和声，从完整鼓组中分出鼓件，最后导出 FLAC 文件和离线试听页。

<p align="center">
  <img src=".github/assets/separation.svg" width="680" alt="本地歌曲分成人声和伴奏，从伴奏识别乐器与鼓组。校正串音与尾音后按辨识结果细分人声和鼓件，导出 FLAC 和离线试听页。">
</p>

<details>
<summary>如何减少串音、误拆和尾音断裂</summary>

应用按局部频谱与相位衰减残留人声，保护鼓点和低频。随后根据录音重叠、谐波、衰减和声像判断能否分轨，同一演奏在相近音色间来回切换时优先保留连续录音。

有演唱和伴奏时，Mega 53 会额外从原曲估计一次人声，处理时间会增加。定轨后，应用只在两次人声估计一致的位置进一步压低串音，将移出的部分放回人声轨。这一步保留贝斯、鼓组和合成器录音。混响、同音齐奏和弱音仍可能串轨。

只要有人声，Mega 53 会再从校正后的总人声提取主唱与和声线索，这会增加一次推理。只有两个候选在同一时段有可区分的频谱、通过串音与延迟副本检查时，才从总人声中分配两条录音。未能分配的部分保留在「其余人声」。齐唱、叠唱和强混响可能难以区分，轨名也不能用来确认歌手身份。

鼓声达到识别门限时，应用在识别伴奏的同一轮计算中提取鼓件线索。人声校正后，按起音、频段、相位和衰减分配完整鼓组录音。康加鼓、铃鼓等归入「其他打击乐」。通鼓与底鼓、踩镲与铃鼓同拍时可能串音。

同音齐奏时会比较泛音差异，并核对几毫秒的延迟副本。弦乐、铜管和木管可以分别保留独奏与合奏片段。候选录音重叠或过强时，按时间和频率分配所在组的声音，左右声道共用分配比例。吉他、键盘的尾音只有在音高、声像与相位连续时才接回原轨。

</details>

「其余吉他」「其余键盘」保留无法确定具体音色的片段。音效、混响等留在「未归类声音」，低于识别门限的基础声部合并为「微弱声部」。这些录音只在有相应声音时出现。所有器乐轨包含余量，全部勾选、解除静音且音量为 100% 时可还原伴奏，再加入人声可还原原曲，允许文件量化误差。

### 在其他软件中混音

结果保存在应用旁的「曲名 · 器乐分轨」文件夹，重名时另建带序号的目录。FLAC 文件均为 44.1 kHz、24 位立体声，起点和增益一致。

| 文件 | 内容 |
| --- | --- |
| `伴奏.flac` | 01–05 的总和。纯人声模式下省略 |
| `01 吉他.flac`、`02 钢琴.flac`、`03 贝斯.flac`、`04 完整鼓组.flac`、`05 其他伴奏.flac` | 五条伴奏基础轨，保留固定编号，便于导入旧工程 |
| `06 人声.flac` | 与伴奏相加还原原曲。纯器乐模式下保留等长静音 |
| 07 起（如有） | 主唱、和声人声、鼓件、其他细分乐器、各组余量、未归类声音和微弱声部 |

**同一组只选一套录音。** 例如，导入 01–06 后想单独调整军鼓，先静音「04 完整鼓组」，再将导出的全部鼓件从同一起点导入，包含「其他打击乐」（如有）。使用主唱、和声人声及其余人声时，先静音「06 人声」。木吉他、电吉他和「其余吉他」与「01 吉他」同理。「05 其他伴奏」可能包含已单列的合成器等乐器。试听页会自动避免重复叠加。长曲建议预留数 GB 临时磁盘空间。

## 在本机构建

需要配备 Apple Silicon 的 Mac、macOS 14.2 或更高版本、Xcode Command Line Tools、uv 和 Python 3.12。首次构建需要联网下载依赖和约 1.4 GB 的默认模型。

先获取源码。已有本地仓库时，直接进入仓库根目录。

```sh
git clone https://github.com/kakarrot-dev/stemscore.git
cd stemscore
```

创建虚拟环境、安装模型并启动应用。

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python engine/models.py
./macos/build.sh
open build/器乐分轨.app
```

看到「拖入一首本地歌曲」和「选择歌曲…」按钮后，就可以[开始分轨](#试听一首歌)。

<p align="center">
  <img src=".github/assets/macos-import.png" width="540" alt="器乐分轨的 macOS 主窗口，提示拖入本地歌曲，列出支持的音频格式和选择歌曲按钮">
</p>

构建脚本生成使用本地临时签名的 `build/器乐分轨.app`，并记录本机 Python 解释器的位置。换电脑、移动解释器或更新引擎、模板后，请重新构建。已有离线页保持原样。

## 命令行

从命令行处理本地音频时，替换第一行中的文件路径。命令会把结果放在 `results/` 下。

```sh
audio="/path/to/song.wav"
mkdir -p results
.venv/bin/python engine/split.py "$audio" results
```

听辨标注保存在其他位置时，可在命令末尾加 `--listening "/path/to/song.wav.听辨.json"`，优先使用指定文件。

## 开发与验证

应用入口是 `engine/split.py`，试听模板为 `engine/player.html`。常规分轨仅生成 FLAC 和离线页，跳过转谱、采样重建和乐理分析。

完整回归包含旧版谱面测试。先用 `--score` 安装所需模型和采样。浏览器交互测试需要 Chrome 或 Chromium，找不到浏览器时会跳过。Spotify 对照测试需要本机 18788 端口空闲。

```sh
.venv/bin/python engine/models.py --score
PYTHONPATH=engine .venv/bin/python -B -m unittest discover -s tests -v
PYTHONPATH=engine .venv/bin/python -B tests/benchmark_score.py
```

基准先用已知候选检查定轨的多拆、漏拆和音色归属，再检查旧版转谱与 MIDI 读回。合成回归不能代表真实歌曲的准确率。参见[开发指南](AGENTS.md)和[变更记录](Changelog.md)。

### 比较首级人声分离

用同一份混音比较 Demucs 加伴奏清理与 Mega 53 BS-RoFormer 总人声输出。默认使用 macOS 的 `say` 合成语音和自制乐器。也可以提供同一起点、等长、增益匹配的独立参考录音。不要用待测模型自己的输出当作参考答案。

```sh
PYTHONPATH=engine .venv/bin/python -B tests/benchmark_vocals.py
PYTHONPATH=engine .venv/bin/python -B tests/benchmark_vocals.py --vocals "独立人声.wav" --backing "独立伴奏.wav"
```

结果包括两路波形信噪比、相对于参考的同相增益、浮点回混误差、耗时和进程峰值内存。基准只比较第一步，不改变应用的默认模型。合成语音不能代表真实演唱，回混误差也不能验证乐器归属。

<details>
<summary>旧版手工听辨工程与对照工具（不随应用打包）</summary>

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

</details>

## 参与贡献

- **反馈分轨问题**　请在 [Issues](https://github.com/kakarrot-dev/stemscore/issues) 中写明 macOS 和应用版本、音频格式、时间点、所选轨道，以及预期和实际听到的声音。例如「测试片段第 8 秒，独听底鼓时能听见军鼓尾音」。
- **提供复现材料**　优先使用自制的短音频或生成信号的脚本。试听页内嵌录音，请勿上传无权分享的歌曲、分轨或试听页。贴日志前请隐去个人路径。
- **提交改动**　Fork 仓库，从 `main` 新建分支，按[开发指南](AGENTS.md)修改。修复问题时请补充回归测试，在 Pull Request 中说明复现步骤、[验证结果](#开发与验证)和未验证的部分。不要提交模型、生成的音频或打包应用。

## 技术致谢

- [Demucs](https://github.com/facebookresearch/demucs) 提供六轨分离模型，用于分开人声和伴奏，并生成可导入混音软件的基础轨。
- [MVSEP Mega 53 v1](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.21) 提供乐器、鼓件和人声的识别线索。StemScore 结合这些线索与实际录音决定保留哪些轨道。
- [PyTorch](https://pytorch.org/) 负责模型推理，[NumPy](https://numpy.org/) 和 [SoundFile](https://github.com/bastibe/python-soundfile) 用于音频处理和文件读写。
- 旧版谱面工程使用 Basic Pitch、Beat This! 和 MuseScore General HQ。模型来源和校验方式见[安装脚本](engine/models.py)。

## 许可证

StemScore 的源代码和文档采用 [MIT 许可证](LICENSE)。第三方依赖、模型权重和采样库各自遵循上游许可。《夜曲》仅用于展示操作界面，仓库不附带歌曲或分轨录音。
