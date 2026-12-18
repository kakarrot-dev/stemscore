# Repository Guidelines

## 项目范围

StemScore 在本地音频上分离声部、估算音符，并生成离线试听页。用简体中文维护界面和文档。清楚区分录音分离、估算谱面与手工重建。不要把导唱标成原唱，也不要用一首歌的速度、和弦、乐器或轨数作为另一首歌的分析结果。

## 修改入口

- 在 `engine/split.py` 维护音频读写、分离和页面打包。保持前六轨统一增益、相同长度和采样率。更改声部顺序时同步检查 `engine/player.html` 的分组和录音导入。
- `engine/drums.py` 细分鼓组，`engine/analysis_audio.py` 估算速度、调性与和弦，`engine/transcribe.py` 生成音符和 MIDI。音符时间以输入起点为零，单位为秒。
- 修改试听页应编辑 `engine/player.html`。手工工程从 `engine/study.py` 打包。保留本地文件校验和 HTML 转义。
- macOS 入口为 `macos/Splitter.swift`，通过标准输出读取进度和结果路径。调整协议时同步更新 Python 和 Swift。
- 可选的原曲对照由 `macos/spotify.py` 和 `macos/spotify.js` 提供，只处理本机曲目匹配和播放控制。

## 验证

在仓库根目录按 [README](README.md) 安装依赖和模型。运行 `PYTHONPATH=engine .venv/bin/python -B -m unittest discover -s tests -v`，确认结果为 OK。改动应用或模板后运行 `./macos/build.sh`，确认生成通过签名检查的应用。

用自制短音频检查独听、组合、鼓组互斥、拖动、循环和导出。测试对照时先循环再载入分轨，确认旧循环已解除，来回切换人声会保留伴奏和播放位置。分轨重合测试只验证时间和电平，不代表逐音准确。

## 文件与交付

只在项目虚拟环境安装依赖。新增生产依赖、提交或推送前取得明确授权。保留用户修改。不要提交歌曲、分轨、谱面、模型、打包应用、凭据或个人路径。先检查 `git diff --cached --check` 和暂存清单。使用方式变动时更新 README 和变更记录，说明未验证范围。
