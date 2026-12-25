"""The declared minimum macOS must cover every binary shipped in the app bundle."""

from __future__ import annotations

import os
import plistlib
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
CHECK = ROOT / "scripts" / "check-min-macos.sh"
SETUP = ROOT / "scripts" / "setup.sh"
PBXPROJ = ROOT / "app" / "LTXDesktop.xcodeproj" / "project.pbxproj"


def _library(path: Path, *flags: str) -> None:
    """Compile an empty dynamic library with the given target flags."""
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path.with_suffix(".c")
    source.write_text("int answer(void) { return 42; }\n")
    subprocess.run(
        ["xcrun", "clang", "-dynamiclib", "-nostdlib", *flags, "-o", str(path), str(source),
         "-Wl,-undefined,dynamic_lookup", "-lSystem"],
        check=True, capture_output=True,
    )
    source.unlink()


def _app(tmp_path: Path, declared: str | None, libraries: dict[str, str]) -> Path:
    """Build a fake bundle: `libraries` maps a file name to its minimum macOS."""
    app = tmp_path / "My App.app"
    contents = app / "Contents"
    contents.mkdir(parents=True)
    info = {"CFBundleName": "Fake"}
    if declared is not None:
        info["LSMinimumSystemVersion"] = declared
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    for name, version in libraries.items():
        _library(contents / "Resources" / name, "-arch", "arm64", f"-mmacosx-version-min={version}")
    return app


def _check(app: Path, **env: str) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if k != "LTX_ALLOW_NEWER_MACOS"}
    return subprocess.run(
        ["bash", str(CHECK), str(app)], capture_output=True, text=True, env=clean | env
    )


def test_passes_when_every_binary_is_covered(tmp_path: Path) -> None:
    result = _check(_app(tmp_path, "26.2", {"old.so": "14.0", "same.dylib": "26.2"}))

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 binaries" in result.stdout


def test_fails_and_names_only_the_newer_binaries(tmp_path: Path) -> None:
    result = _check(_app(tmp_path, "26.0", {"fine lib.so": "26.0", "new lib.so": "26.2"}))

    assert result.returncode == 1
    assert "26.2  Contents/Resources/new lib.so" in result.stderr
    assert "fine lib.so" not in result.stderr


def test_compares_versions_as_numbers(tmp_path: Path) -> None:
    result = _check(_app(tmp_path, "26.2", {"new.so": "26.10"}))

    assert result.returncode == 1
    assert "26.10  Contents/Resources/new.so" in result.stderr


def test_checks_binaries_without_a_known_extension(tmp_path: Path) -> None:
    result = _check(_app(tmp_path, "26.0", {"ffmpeg": "27.0"}))

    assert result.returncode == 1
    assert "27.0  Contents/Resources/ffmpeg" in result.stderr


def test_reads_the_load_command_of_old_binaries(tmp_path: Path) -> None:
    app = _app(tmp_path, "10.12", {})
    # Targets below macOS 10.14 use LC_VERSION_MIN_MACOSX instead of LC_BUILD_VERSION.
    library = app / "Contents" / "old.dylib"
    _library(library, "-arch", "x86_64", "-mmacosx-version-min=10.13")
    shown = subprocess.run(["xcrun", "vtool", "-show-build", library], capture_output=True, text=True)
    assert "LC_VERSION_MIN_MACOSX" in shown.stdout

    result = _check(app)

    assert result.returncode == 1
    assert "10.13  Contents/old.dylib" in result.stderr


def test_fails_when_there_is_nothing_to_check(tmp_path: Path) -> None:
    result = _check(_app(tmp_path, "26.2", {}))

    assert result.returncode == 1
    assert "no binary" in result.stderr


def test_fails_when_the_app_declares_no_minimum(tmp_path: Path) -> None:
    result = _check(_app(tmp_path, None, {"lib.so": "14.0"}))

    assert result.returncode == 1
    assert "LSMinimumSystemVersion" in result.stderr


def test_a_local_build_can_turn_the_error_into_a_warning(tmp_path: Path) -> None:
    result = _check(_app(tmp_path, "26.0", {"new.so": "26.2"}), LTX_ALLOW_NEWER_MACOS="1")

    assert result.returncode == 0
    assert "26.2  Contents/Resources/new.so" in result.stderr
    assert "WARNING" in result.stderr


def _deployment_target() -> str:
    targets = set(re.findall(r"MACOSX_DEPLOYMENT_TARGET = ([\d.]+);", PBXPROJ.read_text()))
    assert len(targets) == 1, targets
    return targets.pop()


def test_setup_and_readme_state_the_deployment_target() -> None:
    target = _deployment_target()

    assert f'MIN_MACOS="{target}"' in SETUP.read_text()
    assert f"| macOS | {target} " in (ROOT / "README.md").read_text()


@pytest.mark.parametrize(
    ("version", "accepted"),
    [("15.7", False), ("26.1", False), ("26.1.9", False),
     ("26.2", True), ("26.2.1", True), ("26.10", True), ("27.0", True), ("27", True)],
)
def test_setup_checks_the_minor_version(tmp_path: Path, version: str, accepted: bool) -> None:
    # A fake Intel `uname` stops the script right after the macOS check, before it installs anything.
    for name, output in {"sw_vers": version, "uname": "x86_64"}.items():
        tool = tmp_path / name
        tool.write_text(f"#!/bin/sh\necho {output}\n")
        tool.chmod(0o755)

    result = subprocess.run(
        ["bash", str(SETUP)], capture_output=True, text=True,
        env=os.environ | {"PATH": f"{tmp_path}:/usr/bin:/bin"},
    )

    assert result.returncode == 1
    assert ("Checking architecture" in result.stdout) is accepted
    assert ("Minimum required: macOS 26.2" in result.stdout) is not accepted
