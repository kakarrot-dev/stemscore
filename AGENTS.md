# Repository Guidelines

## 项目范围

StemScore 的 macOS 应用和常规命令行从本地音频分离人声、伴奏与乐器，输出 FLAC 和离线组合试听页。转谱、采样重建和手工听辨属于独立的旧版工程。用简体中文维护界面和文档。清楚区分录音分离、估算谱面与手工重建。不要把导唱标成原唱，也不要用一首歌的速度、和弦、乐器或轨数作为另一首歌的分析结果。

## 常规分轨

- `engine/split.py` 负责读写、流程调度和页面打包。`prepare_sources` 确定人声与伴奏，`mix_tracks` 组织可听轨，`finish_mix` 校正串音和尾音，最后细分鼓组并导出。保留本地文件校验和 HTML 转义。
- `engine/instruments.py` 提取、筛选候选，`engine/timbre.py` 和 `engine/track_plan.py` 判断是否保留独立声部。Mega 53 的乐器和鼓件候选只读取伴奏，原曲只供其总人声参照使用。先取出鼓件候选，再执行旋律乐器筛选。
- `engine/accompaniment.py` 处理残留人声、组内分配和尾音。校正时保护完整鼓组、贝斯和合成器。跨轨转移必须同步更新相关基础轨、可听轨与伴奏，避免共享数组重复增减。
- 鼓组活跃时才请求鼓件候选。`engine/drums.py` 的 `split_kit` 从校正后的完整鼓组分配底鼓、军鼓、通鼓和踩镲，余量归「其他打击乐」。候选不能直接叠加。证据不足时保留整组，微弱声部沿用原有合并规则。
- `engine/player.html` 用 `family` 和 `role` 组织独听、组合与整组控制。展开和收起只改变显示。播放原曲或伴奏时使用伴奏总轨，改动组合时切换到可相加的单轨并保持播放位置，避免同时播放整组与子轨。
- macOS 入口为 `macos/Splitter.swift`，通过标准输出读取进度和结果路径。调整协议时同步更新 Python 和 Swift。新增运行时模块或资源时核对 `macos/build.sh` 的拷贝清单。默认模型由 `engine/models.py` 安装并校验。

## 输出与兼容性

- 保留 `01 吉他`、`02 钢琴`、`03 贝斯`、`04 完整鼓组`、`05 其他伴奏`、`06 人声` 的顺序和 FLAC 文件名，细分轨从 07 起编号。全部录音共用起点、长度和增益，导出为 44.1 kHz、24 位立体声。旧版录音导入按文件名匹配。
- 确认 01–05 相加还原伴奏，01–06 相加还原施加统一增益后的输入。鼓件含余量相加应还原 04。纯人声模式可省略 `伴奏.flac`，纯器乐模式保留静音的 06。
- 旧版自动谱面入口是 `engine/score_project.py`，沿用 `split_drums` 的三组鼓声。`engine/analysis_audio.py` 还为常规分轨提供声部活动判断。`engine/transcribe.py` 生成音符和 MIDI，音符时间以输入起点为零，单位为秒。
- 手工工程由 `engine/study.py` 打包。旧版试听页使用 `engine/study_player.html` 及 `engine/player_audio.js`、`engine/player_editor.js`、`engine/player_sampler.js`，与常规试听模板分开维护。
- 可选的原曲对照由 `macos/spotify.py` 和 `macos/spotify.js` 提供，只处理本机曲目匹配和播放控制。

## 验证

在仓库根目录按 [README](README.md) 安装依赖。完整回归用 `--score` 补齐旧版测试资源。浏览器用例需要 Chrome 或 Chromium，Spotify 测试需要本机端口 18788 空闲。

```sh
.venv/bin/python engine/models.py --score
PYTHONPATH=engine .venv/bin/python -B -m unittest discover -s tests -v
```

确认测试结果为 OK，说明跳过的用例。改动应用、引擎或常规模板后运行 `./macos/build.sh`，检查 `build/器乐分轨.app` 通过签名验证。

- 常规分轨用自制短音频检查逐件独听、底鼓配贝斯、伴奏去军鼓、整组静音恢复、定位和 FLAC 回混。用无通鼓、弱鼓、同拍敲击与跨块衰减的片段检查误拆、串音和断音。回混结果只说明时间和电平一致，乐器归属需另行核对。
- 修改旧版对照时，检查拖动、循环和 MIDI 导出。先循环再载入分轨，确认旧循环已解除，来回切换人声会保留伴奏和播放位置。

## 文件与交付

只在项目虚拟环境安装依赖。新增生产依赖、提交或推送前取得明确授权。保留用户修改。不要提交歌曲、分轨、谱面、生成的试听页、模型、打包应用、凭据或个人路径。提交前运行 `git diff --cached --check` 和 `git diff --cached --name-status`，检查暂存内容。使用方式变动时更新 README 和变更记录，说明未验证范围。
