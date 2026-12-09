#!/usr/bin/env bash
# Heihachi Studio for macOS: a universal .app inside a .dmg. Runs on a Mac
# (the GitLab pipeline, .gitlab-ci.yml, runs it on GitLab's macOS runners).
#
#   packaging/macos/build-app.sh <version> [okgg-binary]
#
# Expects web/dist to be built already (the kernel embeds it). Builds the
# kernel for Apple silicon and Intel, joins them with lipo, and writes
# dist/HeihachiStudio-<version>-macos.dmg. The app has no Developer ID: the
# first time, macOS refuses it until System Settings → Privacy & Security →
# Open Anyway.
set -euo pipefail

VERSION="${1:?version}"
OKGG="${2:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"          # micro-kernel
DIST="$ROOT/dist"
APP="$DIST/Heihachi Studio.app"

rm -rf "$APP" "$DIST/dmg"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$DIST/dmg"

cd "$ROOT/daemon"
for t in aarch64-apple-darwin x86_64-apple-darwin; do
  cargo build --release --features gui --target "$t"
done
lipo -create -output "$APP/Contents/MacOS/heihachi" \
  target/aarch64-apple-darwin/release/heihachi \
  target/x86_64-apple-darwin/release/heihachi
if [ -n "$OKGG" ] && [ -f "$OKGG" ]; then
  cp "$OKGG" "$APP/Contents/MacOS/okgg"
fi

sed "s/@VERSION@/$VERSION/g" "$HERE/Info.plist" > "$APP/Contents/Info.plist"

# the icon: every size iconutil wants, from the rendered PNGs
ICONSET="$DIST/heihachi.iconset"
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
PNG="$ROOT/assets/icon/png"
cp "$PNG/icon-16.png"   "$ICONSET/icon_16x16.png"
cp "$PNG/icon-32.png"   "$ICONSET/icon_16x16@2x.png"
cp "$PNG/icon-32.png"   "$ICONSET/icon_32x32.png"
cp "$PNG/icon-64.png"   "$ICONSET/icon_32x32@2x.png"
cp "$PNG/icon-128.png"  "$ICONSET/icon_128x128.png"
cp "$PNG/icon-256.png"  "$ICONSET/icon_128x128@2x.png"
cp "$PNG/icon-256.png"  "$ICONSET/icon_256x256.png"
cp "$PNG/icon-512.png"  "$ICONSET/icon_256x256@2x.png"
cp "$PNG/icon-512.png"  "$ICONSET/icon_512x512.png"
cp "$PNG/icon-1024.png" "$ICONSET/icon_512x512@2x.png"
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/heihachi.icns"
rm -rf "$ICONSET"

# an ad-hoc signature: not a Developer ID, but Apple silicon will not run
# unsigned code at all, and lipo invalidated the linker's own signature
codesign --force --deep --sign - "$APP"

cp -R "$APP" "$DIST/dmg/"
ln -s /Applications "$DIST/dmg/Applications"
OUT="$DIST/HeihachiStudio-$VERSION-macos.dmg"
rm -f "$OUT"
# hdiutil's own estimate of the image size can come out short ("No space left
# on device"): give it the folder's size with room to spare
MB=$(du -sm "$DIST/dmg" | cut -f1)
hdiutil create -volname "Heihachi Studio" -srcfolder "$DIST/dmg" -fs HFS+ -size "$((MB + MB / 4 + 20))m" -ov -format UDZO "$OUT"
rm -rf "$DIST/dmg"
echo "built $OUT"
