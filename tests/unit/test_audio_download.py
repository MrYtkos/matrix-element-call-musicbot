
import struct
import wave
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from audio_queue import AudioQueue


@pytest.fixture
def audio_queue(tmp_path):
    return AudioQueue(
        audio_dir=tmp_path / "audio",
        download_format="wav",
        preroll_silence=0,
    )


@pytest.fixture
def media_info():
    return {
        "source_url": "https://example.com/track",
        "title": "Test Track",
        "duration": 1.0,
        "uploader": "Test Artist",
        "stream_url": None,
    }


def create_wav(path):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(
            struct.pack("<h", 1000) * 8000
        )


@pytest.fixture
def mock_metadata(audio_queue, media_info, monkeypatch):
    monkeypatch.setattr(
        "audio_queue.shutil.which",
        lambda name: name,
    )

    mocked = AsyncMock(return_value=(True, media_info))

    monkeypatch.setattr(
        audio_queue,
        "_resolve_media_info",
        mocked,
    )

    return mocked


@pytest.fixture
def mock_download(monkeypatch):
    async def download(*args, **kwargs):
        template = args[args.index("-o") + 1]
        output = Path(template.replace("%(ext)s", "wav"))

        create_wav(output)

        process = AsyncMock()
        process.returncode = 0
        process.communicate.return_value = (b"", b"")

        return process

    mocked = AsyncMock(side_effect=download)

    monkeypatch.setattr(
        "audio_queue.asyncio.create_subprocess_exec",
        mocked,
    )

    return mocked


class TestAudioDownload:

    async def test_empty_query(self, audio_queue):
        success, result = await audio_queue.download_audio(" ")

        assert success is False
        assert result == "Empty query"

    async def test_ytdlp_not_installed(
        self, audio_queue, monkeypatch
    ):
        monkeypatch.setattr(
            "audio_queue.shutil.which",
            lambda name: None,
        )

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is False
        assert "not installed" in result

    async def test_metadata_resolution_failure(
        self, audio_queue, mock_metadata
    ):
        mock_metadata.return_value = (
            False,
            "Track not found",
        )

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is False
        assert result == "Track not found"

    async def test_invalid_metadata(
        self, audio_queue, mock_metadata
    ):
        mock_metadata.return_value = (
            True,
            "Invalid metadata",
        )

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is False
        assert result == "Resolved metadata is invalid"

    async def test_successful_download(
        self, audio_queue, mock_metadata, mock_download
    ):
        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert result["title"] == "Test Track"
        assert result["uploader"] == "Test Artist"
        assert result["duration"] == pytest.approx(1.0)
        assert result["non_cacheable"] is False
        assert Path(result["file"]).is_file()

        mock_download.assert_awaited_once()

    async def test_download_added_to_cache(
        self, audio_queue, mock_metadata, mock_download
    ):
        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True

        cached = audio_queue.download_cache[
            result["source_url"]
        ]

        assert cached["file"] == result["file"]
        assert cached["music_duration"] == pytest.approx(1.0)

    async def test_cached_download_reused(
        self, audio_queue, mock_metadata, mock_download
    ):
        first_ok, first = await audio_queue.download_audio(
            "Test Track"
        )
        second_ok, second = await audio_queue.download_audio(
            "Test Track"
        )

        assert first_ok is True
        assert second_ok is True
        assert first["file"] == second["file"]

        mock_download.assert_awaited_once()

    async def test_search_cache_case_insensitive(
        self, audio_queue, mock_metadata, mock_download
    ):
        await audio_queue.download_audio("Test Track")
        await audio_queue.download_audio("TEST TRACK")

        mock_metadata.assert_awaited_once()
        mock_download.assert_awaited_once()

    async def test_missing_cached_file_downloaded_again(
        self, audio_queue, mock_metadata, mock_download
    ):
        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True

        Path(result["file"]).unlink()

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert Path(result["file"]).exists()
        assert mock_download.await_count == 2

    async def test_temporary_files_removed(
        self, audio_queue, mock_metadata, mock_download
    ):
        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert Path(result["file"]).exists()
        assert not list(audio_queue.audio_dir.glob("*_temp.*"))

    async def test_preroll_silence(
        self, audio_queue, mock_metadata, mock_download
    ):
        audio_queue.preroll_silence = 2.0

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert result["duration"] == pytest.approx(1.0)

        actual_duration = AudioQueue.get_audio_duration(
            result["file"]
        )

        assert actual_duration == pytest.approx(3.0)

    async def test_download_proxy_arguments(
        self, audio_queue, mock_metadata, mock_download
    ):
        audio_queue.proxy = "socks5h://localhost:10808"

        success, _ = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True

        args = mock_download.call_args.args

        assert "--proxy" in args
        assert audio_queue.proxy in args
        assert "--js-runtimes" in args
        assert "node" in args

    async def test_download_format_arguments(
        self, audio_queue, mock_metadata, mock_download
    ):
        success, _ = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True

        args = mock_download.call_args.args

        assert args[args.index("--audio-format") + 1] == "wav"
        assert args[args.index("--audio-quality") + 1] == "0"

    async def test_download_process_failure(
        self, audio_queue, mock_metadata, monkeypatch
    ):
        process = AsyncMock()
        process.returncode = 1
        process.communicate.return_value = (
            b"",
            b"HTTP Error 403: Forbidden",
        )

        monkeypatch.setattr(
            "audio_queue.asyncio.create_subprocess_exec",
            AsyncMock(return_value=process),
        )

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is False
        assert result == "HTTP Error 403: Forbidden"

    async def test_download_without_output_file(
        self, audio_queue, mock_metadata, monkeypatch
    ):
        process = AsyncMock()
        process.returncode = 0
        process.communicate.return_value = (b"", b"")

        monkeypatch.setattr(
            "audio_queue.asyncio.create_subprocess_exec",
            AsyncMock(return_value=process),
        )

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is False
        assert result == "File not found after download"

    async def test_download_process_exception(
        self, audio_queue, mock_metadata, monkeypatch
    ):
        monkeypatch.setattr(
            "audio_queue.asyncio.create_subprocess_exec",
            AsyncMock(
                side_effect=OSError("Process launch failed")
            ),
        )

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is False
        assert result == "Process launch failed"

    async def test_preroll_failure_uses_original(
        self,
        audio_queue,
        mock_metadata,
        mock_download,
        monkeypatch,
    ):
        audio_queue.preroll_silence = 2.0

        monkeypatch.setattr(
            audio_queue,
            "add_silence_to_wav",
            lambda *args: False,
        )

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert Path(result["file"]).exists()

        assert AudioQueue.get_audio_duration(
            result["file"]
        ) == pytest.approx(1.0)

    async def test_oversized_download_not_cached(
        self, audio_queue, mock_metadata, mock_download
    ):
        audio_queue.cache_max_bytes = 100

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert result["non_cacheable"] is True

        assert (
            result["source_url"]
            not in audio_queue.download_cache
        )

    async def test_oversized_download_preserved(
        self, audio_queue, mock_metadata, mock_download
    ):
        audio_queue.cache_max_bytes = 100

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert result["non_cacheable"] is True
        assert Path(result["file"]).exists()

    async def test_oversized_file_deleted_after_playback(
            self, audio_queue, mock_metadata, mock_download
    ):
        audio_queue.cache_max_bytes = 100

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True

        path = Path(result["file"])

        assert path.exists()
        assert result["non_cacheable"] is True

        audio_queue.add_to_queue(
            audio_file=result["file"],
            title=result["title"],
            duration=result["duration"],
            source_url=result["source_url"],
            non_cacheable=result["non_cacheable"],
        )

        track = audio_queue.get_next()

        assert path.exists()

        # Simulate playback completion.
        audio_queue.get_next()

        audio_queue.maybe_delete_track_file(
            track,
            trigger="after_playback",
        )

        assert not path.exists()

    async def test_download_preserved_during_cache_eviction(
            self, audio_queue, mock_metadata, mock_download
    ):
        audio_queue.cache_max_bytes = 17000

        old_file = audio_queue.audio_dir / "old.wav"
        old_file.write_bytes(b"\x00" * 5000)

        success, result = await audio_queue.download_audio(
            "Test Track"
        )

        assert success is True
        assert Path(result["file"]).exists()
        assert not old_file.exists()
        assert result["non_cacheable"] is False
