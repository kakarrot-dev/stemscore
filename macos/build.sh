#!/bin/zsh -f
# 在本机项目中构建，使用与虚拟环境相同的 Python 3.12 解释器。
set -euo pipefail
cd "${0:A:h}/.."
test -f engine/model/nmp.onnx && test -f engine/model/5c90dfd2-34c22ccb.th || { print -u2 '请先运行 .venv/bin/python engine/models.py'; exit 1; }
test -x .venv/bin/python || { print -u2 '缺少 .venv'; exit 1; }
mkdir -p build
tmp=$(mktemp -d "$PWD/build/run.XXXXXXXX")
app="$tmp/器乐分轨.app"
contents="$app/Contents"
res="$contents/Resources"
mkdir -p "$contents/MacOS" "$res/engine" "$tmp/AppIcon.iconset"
plutil -lint macos/Info.plist
cp macos/Info.plist "$contents/"
cp engine/*.py engine/player.html "$res/engine/"
cp -R engine/model "$res/engine/"
.venv/bin/python -B -c 'import sys, pathlib; assert sys.version_info[:2]==(3,12); print(pathlib.Path(sys._base_executable).resolve())' > "$res/python-runtime"
packages=$(.venv/bin/python -B -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cp -R "$packages" "$res/engine/packages"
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
