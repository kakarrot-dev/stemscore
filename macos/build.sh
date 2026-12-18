#!/bin/zsh -f
# 在本机项目中构建，使用与虚拟环境相同的 Python 3.12 解释器。
set -euo pipefail
cd "${0:A:h}/.."
test -x .venv/bin/python || { print -u2 '缺少 .venv'; exit 1; }
models=(engine/model/{5c90dfd2-34c22ccb.th,mega.yaml,mega.ckpt})
for model in "${models[@]}"; do
  test -f "$model" || { print -u2 "缺少 $model，请先运行 .venv/bin/python engine/models.py"; exit 1; }
done
mkdir -p build
tmp=$(mktemp -d "$PWD/build/run.XXXXXXXX")
app="$tmp/器乐分轨.app"
contents="$app/Contents"
res="$contents/Resources"
mkdir -p "$contents/MacOS" "$res/engine/model" "$tmp/AppIcon.iconset"
plutil -lint macos/Info.plist
cp macos/Info.plist "$contents/"
cp LICENSE "$res/StemScore-LICENSE.txt"
cp engine/{split,accompaniment,instruments,timbre,track_plan,analysis_audio,drums,models,listening}.py engine/player.html "$res/engine/"
cp "${models[@]}" "$res/engine/model/"
.venv/bin/python -B -c 'import sys, pathlib; assert sys.version_info[:2]==(3,12); print(pathlib.Path(sys._base_executable).resolve())' > "$res/python-runtime"
packages=$(.venv/bin/python -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
/usr/bin/rsync -a --exclude='/beat_this*' --exclude='/mido*' --exclude='/muscriptor*' \
  --exclude='/onnxruntime*' --exclude='__pycache__' "$packages/" "$res/engine/packages/"
for size in 16 32 128 256 512; do
  for mult in 1 2; do
    suffix=""
    if [[ $mult = 2 ]]; then suffix="@2x"; fi
    sips -Z $((size * mult)) .github/assets/logo.png --out "$tmp/AppIcon.iconset/icon_${size}x${size}${suffix}.png" >/dev/null
  done
done
iconutil -c icns "$tmp/AppIcon.iconset" -o "$res/AppIcon.icns"
swiftc -O -target arm64-apple-macos14.2 -framework AppKit -framework UniformTypeIdentifiers macos/Splitter.swift -o "$contents/MacOS/Splitter"
codesign --force --sign - "$app"
codesign --verify --strict --deep "$app"
if [[ -e build/器乐分轨.app ]]; then mv build/器乐分轨.app "$tmp/previous.app"; fi
mv "$app" build/器乐分轨.app
print '已生成 build/器乐分轨.app'
