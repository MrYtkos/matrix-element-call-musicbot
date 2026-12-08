
import json
from unittest.mock import AsyncMock

import pytest

from audio_queue import AudioQueue


@pytest.fixture
def audio_queue(tmp_path):
    return AudioQueue(audio_dir=tmp_path / "audio")


@pytest.fixture
def media_info():
    return {
        "webpage_url": "https://www.youtube.com/watch?v=abc",
        "title": "Test   Track",
        "duration": 180,
        "uploader": "Test Artist",
        "url": "https://example.com/audio.opus",
    }


@pytest.fixture
def mock_ytdlp(monkeypatch):
    monkeypatch.setattr(
        "audio_queue.shutil.which",
        lambda name: name,
    )


class TestMediaInfo:

    async def test_resolve_direct_url(
        self, audio_queue, media_info, monkeypatch
    ):
        command = AsyncMock(
            return_value=(0, json.dumps(media_info), "")
        )
        monkeypatch.setattr(
            audio_queue, "_run_command", command
        )

        success, result = await audio_queue._resolve_media_info(
            "yt-dlp",
            media_info["webpage_url"],
        )

        assert success is True
        assert result["title"] == "Test Track"
        assert result["duration"] == 180.0
        assert result["uploader"] == "Test Artist"
        assert result["source_url"] == media_info["webpage_url"]
        assert result["stream_url"] == media_info["url"]

        command.assert_awaited_once()

    async def test_resolve_search_query(
        self, audio_queue, media_info, monkeypatch
    ):
        command = AsyncMock(
            return_value=(
                0,
                json.dumps({"entries": [media_info]}),
                "",
            )
        )
        monkeypatch.setattr(
            audio_queue, "_run_command", command
        )

        success, result = await audio_queue._resolve_media_info(
            "yt-dlp",
            "Test Artist Test Track",
        )

        assert success is True
        assert result["title"] == "Test Track"
        assert (
            "ytsearch1:Test Artist Test Track"
            in command.call_args.args
        )

    @pytest.mark.parametrize(
        "stderr, expected",
        [
            ("Connection timed out", "Connection timed out"),
            ("", "Failed to resolve media info"),
        ],
    )
    async def test_resolve_command_failure(
        self, audio_queue, monkeypatch, stderr, expected
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(return_value=(1, "", stderr)),
        )

        success, result = await audio_queue._resolve_media_info(
            "yt-dlp", "Test Track"
        )

        assert success is False
        assert result == expected

    async def test_invalid_metadata_json(
        self, audio_queue, monkeypatch
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(return_value=(0, "invalid json", "")),
        )

        success, result = await audio_queue._resolve_media_info(
            "yt-dlp", "Test Track"
        )

        assert success is False
        assert result == "Could not parse media metadata"

    async def test_no_playable_result(
        self, audio_queue, monkeypatch
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(0, '{"entries": []}', "")
            ),
        )

        success, result = await audio_queue._resolve_media_info(
            "yt-dlp", "Missing Track"
        )

        assert success is False
        assert result == "No playable result found"

    async def test_missing_optional_metadata(
        self, audio_queue, monkeypatch
    ):
        metadata = {
            "webpage_url": "https://example.com/track"
        }

        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(0, json.dumps(metadata), "")
            ),
        )

        success, result = await audio_queue._resolve_media_info(
            "yt-dlp", "Test Track"
        )

        assert success is True
        assert result["title"] == "track"
        assert result["duration"] is None
        assert result["uploader"] is None
        assert result["stream_url"] is None

    async def test_proxy_passed_to_ytdlp(
        self, audio_queue, media_info, monkeypatch
    ):
        audio_queue.proxy = "socks5h://localhost:10808"

        command = AsyncMock(
            return_value=(0, json.dumps(media_info), "")
        )
        monkeypatch.setattr(
            audio_queue, "_run_command", command
        )

        await audio_queue._resolve_media_info(
            "yt-dlp", "Test Track"
        )

        args = command.call_args.args

        assert "--proxy" in args
        assert audio_queue.proxy in args
        assert "--js-runtimes" in args
        assert "node" in args

    @pytest.mark.parametrize("mode", ["fast", "accurate"])
    async def test_search_mode_arguments(
        self, audio_queue, media_info, monkeypatch, mode
    ):
        audio_queue.search_mode = mode

        command = AsyncMock(
            return_value=(0, json.dumps(media_info), "")
        )
        monkeypatch.setattr(
            audio_queue, "_run_command", command
        )

        await audio_queue._resolve_media_info(
            "yt-dlp", "Test Track"
        )

        args = command.call_args.args

        assert ("--socket-timeout" in args) is (mode == "fast")


class TestDirectStream:

    async def test_resolve_stream_url(
        self, audio_queue, monkeypatch
    ):
        url = "https://example.com/audio.opus"

        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(return_value=(0, url + "\n", "")),
        )

        success, result = await audio_queue._resolve_direct_stream_url(
            "yt-dlp", "Test Track"
        )

        assert success is True
        assert result == url

    async def test_multiple_stream_urls(
        self, audio_queue, monkeypatch
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(
                    0,
                    (
                        "https://example.com/first\n"
                        "https://example.com/second\n"
                    ),
                    "",
                )
            )
        )

        success, result = await audio_queue._resolve_direct_stream_url(
            "yt-dlp", "Test Track"
        )

        assert success is True
        assert result == "https://example.com/first"

    async def test_empty_stream_url(
        self, audio_queue, monkeypatch
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(return_value=(0, "\n", "")),
        )

        success, result = await audio_queue._resolve_direct_stream_url(
            "yt-dlp", "Test Track"
        )

        assert success is False
        assert result == "No direct stream URL returned"

    async def test_stream_command_failure(
        self, audio_queue, monkeypatch
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(return_value=(1, "", "HTTP 403")),
        )

        success, result = await audio_queue._resolve_direct_stream_url(
            "yt-dlp", "Test Track"
        )

        assert success is False
        assert result == "HTTP 403"


class TestStreamSource:

    async def test_empty_query(self, audio_queue):
        success, result = await audio_queue.resolve_stream_source(" ")

        assert success is False
        assert result == "Empty query"

    async def test_ytdlp_missing(
        self, audio_queue, monkeypatch
    ):
        monkeypatch.setattr(
            "audio_queue.shutil.which",
            lambda name: None,
        )

        success, result = await audio_queue.resolve_stream_source(
            "Test Track"
        )

        assert success is False
        assert "not installed" in result

    async def test_successful_stream_resolution(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        metadata = {
            "source_url": "https://example.com/track",
            "title": "Test Track",
            "duration": 180.0,
            "uploader": "Test Artist",
        }
        stream_url = "https://example.com/audio.opus"

        monkeypatch.setattr(
            audio_queue,
            "_resolve_media_info",
            AsyncMock(return_value=(True, metadata)),
        )
        monkeypatch.setattr(
            audio_queue,
            "_resolve_direct_stream_url",
            AsyncMock(return_value=(True, stream_url)),
        )

        success, result = await audio_queue.resolve_stream_source(
            "Test Track"
        )

        assert success is True
        assert result == {
            **metadata,
            "stream_url": stream_url,
        }

    async def test_stream_resolution_failure(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        monkeypatch.setattr(
            audio_queue,
            "_resolve_media_info",
            AsyncMock(return_value=(True, {})),
        )
        monkeypatch.setattr(
            audio_queue,
            "_resolve_direct_stream_url",
            AsyncMock(return_value=(False, "HTTP 403")),
        )

        success, result = await audio_queue.resolve_stream_source(
            "Test Track"
        )

        assert success is False
        assert result == "HTTP 403"

    async def test_metadata_failure_with_valid_stream(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        monkeypatch.setattr(
            audio_queue,
            "_resolve_media_info",
            AsyncMock(return_value=(False, "Metadata error")),
        )
        monkeypatch.setattr(
            audio_queue,
            "_resolve_direct_stream_url",
            AsyncMock(
                return_value=(
                    True,
                    "https://example.com/audio.opus",
                )
            ),
        )

        success, result = await audio_queue.resolve_stream_source(
            "Test Track"
        )

        assert success is True
        assert result["title"] == "Test Track"
        assert result["duration"] is None
        assert result["uploader"] is None


class TestPlaylistResolution:

    async def test_plain_search_is_not_playlist(self, audio_queue):
        success, result = await audio_queue.resolve_playlist_entries(
            "Test Track"
        )

        assert success is True
        assert result == {
            "is_playlist": False,
            "title": None,
            "entries": [],
        }

    async def test_playlist_entries(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        metadata = {
            "title": "Test   Playlist",
            "entries": [
                {"url": "https://example.com/first"},
                {"url": "https://example.com/second"},
            ],
        }

        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(0, json.dumps(metadata), "")
            ),
        )

        success, result = await audio_queue.resolve_playlist_entries(
            "https://example.com/playlist"
        )

        assert success is True
        assert result == {
            "is_playlist": True,
            "title": "Test Playlist",
            "entries": [
                "https://example.com/first",
                "https://example.com/second",
            ],
        }

    async def test_playlist_duplicates_removed(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        metadata = {
            "entries": [
                {"url": "https://example.com/first"},
                {"url": "https://example.com/first"},
                {"url": "https://example.com/second"},
            ]
        }

        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(0, json.dumps(metadata), "")
            ),
        )

        success, result = await audio_queue.resolve_playlist_entries(
            "https://example.com/playlist"
        )

        assert success is True
        assert len(result["entries"]) == 2

    async def test_playlist_video_id_conversion(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        metadata = {
            "entries": [
                {"url": "abc", "id": "abc"},
            ]
        }

        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(0, json.dumps(metadata), "")
            ),
        )

        success, result = await audio_queue.resolve_playlist_entries(
            "https://example.com/playlist"
        )

        assert success is True
        assert result["entries"] == [
            "https://www.youtube.com/watch?v=abc"
        ]

    async def test_invalid_playlist_entries(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        metadata = {
            "entries": [
                None,
                "invalid",
                {},
                {"url": ""},
                {"url": "invalid"},
                {"url": "https://example.com/valid"},
            ]
        }

        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(0, json.dumps(metadata), "")
            ),
        )

        success, result = await audio_queue.resolve_playlist_entries(
            "https://example.com/playlist"
        )

        assert success is True
        assert result["entries"] == [
            "https://example.com/valid"
        ]

    async def test_empty_playlist(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(
                return_value=(0, '{"entries": []}', "")
            ),
        )

        success, result = await audio_queue.resolve_playlist_entries(
            "https://example.com/playlist"
        )

        assert success is True
        assert result["is_playlist"] is False
        assert result["entries"] == []

    async def test_playlist_command_failure(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(return_value=(1, "", "HTTP 403")),
        )

        success, result = await audio_queue.resolve_playlist_entries(
            "https://example.com/playlist"
        )

        assert success is False
        assert result == "HTTP 403"

    async def test_invalid_playlist_json(
        self, audio_queue, monkeypatch, mock_ytdlp
    ):
        monkeypatch.setattr(
            audio_queue,
            "_run_command",
            AsyncMock(return_value=(0, "invalid json", "")),
        )

        success, result = await audio_queue.resolve_playlist_entries(
            "https://example.com/playlist"
        )

        assert success is False
        assert result == "Could not parse playlist metadata"
