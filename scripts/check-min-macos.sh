#!/usr/bin/env bash
# check-min-macos.sh
# Fail when a binary of the .app bundle needs a newer macOS than the app declares.
#
# The tag of a wheel is not enough: the MLX wheels tagged macosx_26_0 hold binaries
# built for 26.2. Homebrew builds ffmpeg for the macOS of the build machine.
#
# LTX_ALLOW_NEWER_MACOS=1 turns the error into a warning, for a build that stays on
# this Mac. Never use it for a DMG that will be published.

set -euo pipefail

APP_PATH="${1:?Usage: $0 <path-to-app.bundle>}"
APP_PATH="${APP_PATH%/}"

DECLARED="$(/usr/libexec/PlistBuddy -c 'Print :LSMinimumSystemVersion' \
    "$APP_PATH/Contents/Info.plist" 2>/dev/null || true)"
if [[ ! "$DECLARED" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
    echo "ERROR: no valid LSMinimumSystemVersion in $APP_PATH/Contents/Info.plist" >&2
    exit 1
fi

# Highest macOS version that the slices of a binary ask for. LC_BUILD_VERSION calls it
# "minos", the older LC_VERSION_MIN_MACOSX calls it "version".
required_macos() {
    xcrun vtool -show-build "$1" | awk '
        $1 == "cmd" { cmd = $2 }
        (cmd == "LC_BUILD_VERSION" && $1 == "minos") ||
        (cmd == "LC_VERSION_MIN_MACOSX" && $1 == "version") { print $2 }
    ' | sort -V | tail -1
}

# True when version $1 is higher than version $2 (26.10 > 26.2, 26 = 26.0).
is_newer() {
    awk -v a="$1" -v b="$2" 'BEGIN {
        split(a, x, "."); split(b, y, ".")
        for (i = 1; i <= 3; i++) if (x[i] + 0 != y[i] + 0) exit !(x[i] + 0 > y[i] + 0)
        exit 1
    }'
}

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

# Look at the content, not at the name: ffmpeg and python have no extension. A universal
# binary also gets one line per architecture, dropped here.
find "$APP_PATH" -type f -print0 | xargs -0 file --mime-type > "$WORK_DIR/types"
sed -n '/ (for architecture [^)]*):/d; s/: *application\/x-mach-binary.*$//p' \
    "$WORK_DIR/types" > "$WORK_DIR/binaries"

COUNT="$(wc -l < "$WORK_DIR/binaries" | tr -d ' ')"
if [ "$COUNT" -eq 0 ]; then
    echo "ERROR: no binary found in $APP_PATH" >&2
    exit 1
fi

PROBLEMS=""
while IFS= read -r binary; do
    required="$(required_macos "$binary")"
    if [ -z "$required" ]; then
        PROBLEMS+="  unknown  ${binary#"$APP_PATH"/}"$'\n'
    elif is_newer "$required" "$DECLARED"; then
        PROBLEMS+="  $required  ${binary#"$APP_PATH"/}"$'\n'
    fi
done < "$WORK_DIR/binaries"

if [ -z "$PROBLEMS" ]; then
    echo "Minimum macOS $DECLARED covers the $COUNT binaries of the bundle"
    exit 0
fi

LEVEL="ERROR"
[ "${LTX_ALLOW_NEWER_MACOS:-}" = "1" ] && LEVEL="WARNING"
{
    echo "$LEVEL: the app declares macOS $DECLARED, but these binaries need a newer version:"
    printf '%s' "$PROBLEMS"
    if [ "$LEVEL" = "WARNING" ]; then
        echo "Do not publish this build (LTX_ALLOW_NEWER_MACOS=1)."
    else
        echo "Build on the macOS version of the CI runner, or raise MACOSX_DEPLOYMENT_TARGET."
        echo "For a build that stays on this Mac, set LTX_ALLOW_NEWER_MACOS=1."
    fi
} >&2
[ "$LEVEL" = "WARNING" ]
