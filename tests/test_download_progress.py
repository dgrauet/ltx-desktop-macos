"""The progress of a download is the real one: the real library, a Hub served by this Mac."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import main
import pytest
from engine import model_files
from engine.download_progress import DownloadProgress
from engine.model_download_manager import ModelDownloadManager
from fake_hub import SHA, FakeHub
from fastapi.testclient import TestClient
from hf_cache import put, put_shared
from huggingface_hub import constants
from huggingface_hub.utils import _xet

Q4, GEMMA = "dgrauet/ltx-2.3-mlx-q4", "mlx-community/gemma-3-12b-it-4bit"
TRANSFORMER = "transformer-distilled-1.1.safetensors"
SHARD = "model-00001-of-00002.safetensors"
MB = 1_000_000
CONFIG = 1000
VIDEO_FILES = {
    "config.json": CONFIG,
    **{name: 1 * MB for name in model_files.part_files(Q4)},
    TRANSFORMER: 4 * MB,
}
VIDEO_TOTAL = sum(VIDEO_FILES.values())
REPOS = {
    # The dev weights are in the repo, but not in this download.
    Q4: {**VIDEO_FILES, "transformer-dev.safetensors": 50 * MB},
    GEMMA: {"config.json": CONFIG, SHARD: 2 * MB, "model-00002-of-00002.safetensors": MB},
}
client = TestClient(main.app)


def _point_library_to(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    template = constants.HUGGINGFACE_CO_URL_TEMPLATE.replace(constants.ENDPOINT, url)
    monkeypatch.setattr(constants, "ENDPOINT", url)
    monkeypatch.setattr(constants, "HUGGINGFACE_CO_URL_TEMPLATE", template)  # built at import


@pytest.fixture(autouse=True)
def _never_the_real_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    resolve = socket.getaddrinfo

    def local_only(host: str, *args: Any, **kwargs: Any) -> list:
        assert host in ("127.0.0.1", b"127.0.0.1"), f"a test tried to reach {host}"
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    monkeypatch.setattr(main, "model_download_manager", ModelDownloadManager())
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", True)
    monkeypatch.setattr(constants, "DOWNLOAD_CHUNK_SIZE", 50_000)
    monkeypatch.setenv("HF_XET_CACHE", str(tmp_path / "xet"))
    monkeypatch.setattr(_xet, "XET_CONNECTION_INFO_CACHE", {})
    # No pause between the library's attempts
    quick = SimpleNamespace(sleep=lambda s: None, time=time.time)
    monkeypatch.setattr("huggingface_hub.file_download.time", quick)


@pytest.fixture(params=["http", "xet"])
def hub(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHub]:
    fake = FakeHub(REPOS, xet=request.param == "xet")
    fake.start()
    _point_library_to(fake.url, monkeypatch)
    yield fake
    fake.release.set()
    # Before the settings go back to the real ones: a download left behind would then use them.
    for thread in Download.threads:
        thread.join()
    Download.threads.clear()
    fake.stop()


class Download:
    """A download in the background, watched through the API."""

    threads: ClassVar[list[threading.Thread]] = []

    def __init__(self, model_id: str) -> None:
        self.id = model_id
        main.model_download_manager.start_download(self.id, model_id)
        self.seen = [self.status()]
        self.thread = threading.Thread(target=self._run)
        self.threads.append(self.thread)
        self.thread.start()

    def _run(self) -> None:
        try:
            main.model_download_manager.download_model(self.id, self.id)
        except Exception:  # noqa: S110 - the status tells it
            pass

    def status(self) -> dict:
        response = client.get(f"/api/v1/models/download/{self.id}/status")
        assert response.status_code == 200, response.text
        return response.json()

    def until(self, reached: Callable[[dict], bool]) -> dict:
        """Poll until a condition holds, keeping every status."""
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            self.seen.append(self.status())
            if reached(self.seen[-1]):
                return self.seen[-1]
            time.sleep(0.005)
        raise AssertionError(f"never reached, last status: {self.seen[-1]}")

    def end(self) -> dict:
        last = self.until(lambda s: s["status"] in ("completed", "failed"))
        self.thread.join()
        for key in ("downloaded_bytes", "progress"):
            values = [s[key] for s in self.seen]
            assert values == sorted(values), f"{key} went backwards"
        return last


def _hold(hub: FakeHub, held: dict[str, int]) -> threading.Event:
    """Stop sending these files after a number of bytes, until the event is set.

    Hold one Xet block at most (the end of a file): ``hf_xet`` opens few connections at first.
    """
    release = hub.release = threading.Event()

    def wait(name: str, sent: int) -> None:
        if sent >= held.get(name, sent + 1):
            release.wait(30)

    hub.before_block = wait
    return release


def test_reports_the_bytes_received(hub: FakeHub) -> None:
    release = _hold(hub, {TRANSFORMER: 3_500_000})
    download = Download("ltx-2.3-mlx-q4")
    held = download.until(lambda s: s["downloaded_bytes"] >= VIDEO_TOTAL - 700_000)
    assert held["status"] == "downloading"
    assert held["total_bytes"] == VIDEO_TOTAL  # neither the whole repo nor the rounded catalog
    assert held["downloaded_bytes"] <= VIDEO_TOTAL - 400_000
    assert held["progress"] == pytest.approx(held["downloaded_bytes"] / VIDEO_TOTAL)
    release.set()
    end = download.end()
    assert (end["status"], end["progress"], end["error"]) == ("completed", 1.0, None)
    assert end["downloaded_bytes"] == VIDEO_TOTAL
    used_xet = any("/xorb/" in r for r in hub.requests)
    assert used_xet == hub.xet


def test_resume_starts_from_what_is_on_disk(hub: FakeHub) -> None:
    left = (TRANSFORMER, "vocoder.safetensors")
    done = {name: size for name, size in VIDEO_FILES.items() if name not in left}
    snapshot = put(Q4, *done, sha=SHA)
    for name, size in done.items():
        (snapshot / name).write_bytes(bytes(size))
    release = _hold(hub, dict.fromkeys(left, 0))
    download = Download("ltx-2.3-mlx-q4")
    first = download.until(lambda s: s["total_bytes"] is not None)
    assert first["total_bytes"] == VIDEO_TOTAL
    assert first["downloaded_bytes"] == VIDEO_TOTAL - 5 * MB
    assert first["speed_bytes_per_s"] == 0  # those bytes were not received now
    release.set()
    assert download.end()["downloaded_bytes"] == VIDEO_TOTAL
    assert not any("connector" in r for r in hub.requests if "/resolve/" in r)


def test_two_downloads_do_not_mix(hub: FakeHub) -> None:
    release = _hold(hub, {TRANSFORMER: 3_500_000, SHARD: 1_700_000})
    video, gemma = Download("ltx-2.3-mlx-q4"), Download("gemma-3-12b-it-4bit")
    gemma_total = 3 * MB + CONFIG
    enough = gemma.until(lambda s: s["downloaded_bytes"] >= gemma_total - 500_000)
    assert enough["total_bytes"] == gemma_total
    enough = video.until(lambda s: s["downloaded_bytes"] >= VIDEO_TOTAL - 700_000)
    assert enough["total_bytes"] == VIDEO_TOTAL
    assert gemma.status()["downloaded_bytes"] <= gemma_total - 200_000
    release.set()
    assert video.end()["downloaded_bytes"] == VIDEO_TOTAL
    assert gemma.end()["downloaded_bytes"] == gemma_total


@pytest.mark.parametrize("hub", ["http"], indirect=True)
def test_failure_halfway_keeps_the_progress_and_the_retry_continues(hub: FakeHub) -> None:
    def cut(name: str, sent: int) -> None:
        if name == TRANSFORMER and sent >= 2 * MB:
            raise ConnectionError

    hub.before_block = cut
    end = Download("ltx-2.3-mlx-q4").end()
    assert end["status"] == "failed" and end["error"]
    assert 2 * MB <= end["downloaded_bytes"] <= VIDEO_TOTAL - 2 * MB
    assert end["total_bytes"] == VIDEO_TOTAL

    release = _hold(hub, {TRANSFORMER: 0})
    retry = Download("ltx-2.3-mlx-q4")
    start = retry.until(lambda s: s["total_bytes"] is not None)
    assert start["downloaded_bytes"] >= VIDEO_TOTAL - 4 * MB - 8 * MB
    release.set()
    assert retry.end()["status"] == "completed"


@pytest.mark.parametrize("hub", ["http"], indirect=True)
def test_a_file_restarted_by_the_server_does_not_move_the_bar_back(hub: FakeHub) -> None:
    hub.ignore_range = True
    cuts = []

    def cut_once(name: str, sent: int) -> None:
        if name == TRANSFORMER and sent >= 3 * MB and not cuts:
            cuts.append(sent)
            raise ConnectionError

    hub.before_block = cut_once
    end = Download("ltx-2.3-mlx-q4").end()
    assert cuts and end["status"] == "completed"


@pytest.mark.parametrize("hub", ["xet"], indirect=True)
def test_a_file_shared_with_another_model_is_not_counted_as_left(hub: FakeHub) -> None:
    """The library links it from the store of all repos, without any progress."""
    name = "connector.safetensors"
    put_shared("dgrauet/ltx-2.3-mlx-q8", name, hub.digest(Q4, name), 1 * MB)
    release = _hold(hub, dict.fromkeys(VIDEO_FILES, 0))
    download = Download("ltx-2.3-mlx-q4")
    first = download.until(lambda s: s["total_bytes"] is not None)
    assert first["downloaded_bytes"] == 1 * MB
    release.set()
    assert download.end()["downloaded_bytes"] == VIDEO_TOTAL


def test_catalog_sizes_when_the_hub_does_not_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    put(Q4, "connector.safetensors")
    _point_library_to("http://127.0.0.1:9", monkeypatch)
    end = Download("ltx-2.3-mlx-q4").end()
    assert end["status"] == "failed"
    assert end["total_bytes"] == 20_480_000_000
    assert end["downloaded_bytes"] == 6_340_000_000


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def progress(clock: Clock) -> DownloadProgress:
    result = DownloadProgress(clock)
    result.set_plan(total=1000 * MB, present=100 * MB)
    return result


def _receive(progress: DownloadProgress, clock: Clock, seconds: int, per_second: int) -> None:
    bar = progress.tqdm_class()(name="huggingface_hub.snapshot_download.transfer", total=0)
    for _ in range(seconds):
        clock.now += 1
        bar.update(per_second)


def test_speed_and_remaining_time(progress: DownloadProgress, clock: Clock) -> None:
    _receive(progress, clock, 20, 5 * MB)
    early = progress.snapshot()
    assert early["speed_bytes_per_s"] == pytest.approx(5 * MB)
    assert early["eta_s"] is None  # too soon
    _receive(progress, clock, 40, 5 * MB)
    assert progress.snapshot()["eta_s"] == 120  # 600 MB left


def test_no_remaining_time_while_the_speed_changes(
    progress: DownloadProgress, clock: Clock
) -> None:
    _receive(progress, clock, 60, 5 * MB)
    _receive(progress, clock, 25, 1 * MB)
    after = progress.snapshot()
    assert after["speed_bytes_per_s"] == pytest.approx(1 * MB)
    assert after["eta_s"] is None


def test_silence_is_reported_and_ends_with_the_next_byte(
    progress: DownloadProgress, clock: Clock
) -> None:
    _receive(progress, clock, 60, 5 * MB)
    clock.now += 29
    assert progress.snapshot()["stalled_s"] is None
    clock.now += 1
    stalled = progress.snapshot()
    assert (stalled["stalled_s"], stalled["speed_bytes_per_s"], stalled["eta_s"]) == (30, 0, None)
    assert stalled["downloaded_bytes"] == 400 * MB
    _receive(progress, clock, 1, 1)
    assert progress.snapshot()["stalled_s"] is None


def test_no_remaining_time_when_data_stops(progress: DownloadProgress, clock: Clock) -> None:
    _receive(progress, clock, 60, 5 * MB)
    assert progress.snapshot()["eta_s"] is not None
    clock.now += 10
    assert progress.snapshot()["eta_s"] is None


def test_a_download_that_waits_for_the_other_is_not_a_connection_problem(clock: Clock) -> None:
    manager = main.model_download_manager
    for name in ("video", "gemma"):
        manager.start_download(name, name)
        manager._downloads[name] |= {"status": "downloading", "progress": DownloadProgress(clock)}
        manager._downloads[name]["progress"].set_plan(total=1000 * MB, present=0)
    clock.now += 10
    _receive(manager._downloads["video"]["progress"], clock, 25, MB)
    status = manager.get_download_status("gemma")
    assert (status["stalled_s"], status["waiting"]) == (None, True)
    assert manager.get_download_status("video")["waiting"] is False
    clock.now += 30
    status = manager.get_download_status("gemma")
    assert (status["stalled_s"], status["waiting"]) == (65, False)
    _receive(manager._downloads["video"]["progress"], clock, 5, MB)
    assert manager.get_download_status("video")["speed_bytes_per_s"] > 0
    manager.fail_download("video", "x")
    status = manager.get_download_status("video")
    assert (status["stalled_s"], status["speed_bytes_per_s"]) == (None, 0)


def test_silence_before_the_first_byte_is_reported(clock: Clock) -> None:
    progress = DownloadProgress(clock)
    clock.now += 31
    assert progress.snapshot()["stalled_s"] == 31
    assert progress.snapshot()["total_bytes"] is None


def test_waiting_for_the_last_file_to_be_put_in_place_is_not_a_stall(
    progress: DownloadProgress, clock: Clock
) -> None:
    _receive(progress, clock, 90, 10 * MB)
    clock.now += 60
    assert progress.snapshot()["stalled_s"] is None


def test_bytes_taken_back_do_not_move_the_bar_back(progress: DownloadProgress) -> None:
    """The library takes them back when the server sends a file again from its beginning."""
    bar = progress.tqdm_class()(name="huggingface_hub.snapshot_download.transfer", total=0)
    bar.update(50 * MB)
    bar.update(-50 * MB)
    assert progress.snapshot()["downloaded_bytes"] == 150 * MB
    bar.update(60 * MB)
    assert progress.snapshot()["downloaded_bytes"] == 160 * MB


def test_blocks_received_but_not_written_yet_count(progress: DownloadProgress) -> None:
    """With Xet the first blocks are written long after the first bytes arrive."""
    bar = progress.tqdm_class()
    received = bar(name="huggingface_hub.snapshot_download.transfer", total=0)
    written = bar(name="huggingface_hub.snapshot_download", total=0)
    received.update(64 * MB)
    assert progress.snapshot()["downloaded_bytes"] == 164 * MB
    written.update(80 * MB)  # part of it did not have to be transferred
    assert progress.snapshot()["downloaded_bytes"] == 180 * MB
    bar(total=12).update(1)  # the bar that counts files
    assert progress.snapshot()["downloaded_bytes"] == 180 * MB
