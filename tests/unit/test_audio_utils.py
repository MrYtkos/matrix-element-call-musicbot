
import struct
import wave
from unittest.mock import patch

import pytest

from audio_queue import AudioQueue


@pytest.fixture
def audio_queue(tmp_path):
    return AudioQueue(audio_dir=tmp_path / "audio")


@pytest.fixture
def wav_file(tmp_path):
    path = tmp_path / "test.wav"

    sample_rate = 8000
    duration = 1
    sample_count = sample_rate * duration

    samples = struct.pack("<h", 1000) * sample_count

    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(samples)

    return path


class TestAudioConfiguration:

    @pytest.mark.parametrize(
        "quality, expected",
        [
            ("best", "0"),
            ("medium", "5"),
            ("worst", "10"),
            ("invalid", "0"),
            (" BEST ", "0"),
        ],
    )
    def test_audio_quality(self, tmp_path, quality, expected):
        queue = AudioQueue(
            audio_dir=tmp_path / "audio",
            audio_quality=quality,
        )

        assert queue.get_audio_quality_for_ytdlp() == expected

    @pytest.mark.parametrize(
        "download_format, expected",
        [
            ("wav", "wav"),
            ("mp3", "mp3"),
            ("ogg", "vorbis"),
            ("m4a", "m4a"),
            ("opus", "opus"),
            ("invalid", "wav"),
            (" OPUS ", "opus"),
        ],
    )
    def test_download_format(
        self, tmp_path, download_format, expected
    ):
        queue = AudioQueue(
            audio_dir=tmp_path / "audio",
            download_format=download_format,
        )

        assert queue.ytdlp_audio_format == expected

    @pytest.mark.parametrize(
        "mode, expected",
        [
            ("fast", "fast"),
            ("accurate", "accurate"),
            ("invalid", "fast"),
            (" FAST ", "fast"),
        ],
    )
    def test_search_mode(self, tmp_path, mode, expected):
        queue = AudioQueue(
            audio_dir=tmp_path / "audio",
            search_mode=mode,
        )

        assert queue.search_mode == expected

    def test_negative_search_parameters(self, tmp_path):
        queue = AudioQueue(
            audio_dir=tmp_path / "audio",
            search_timeout_seconds=-10,
            extractor_retries=-5,
        )

        assert queue.search_timeout_seconds == 0
        assert queue.extractor_retries == 0

    @pytest.mark.parametrize("proxy", ["", None])
    def test_proxy_disabled(self, tmp_path, proxy):
        queue = AudioQueue(
            audio_dir=tmp_path / "audio",
            proxy=proxy,
        )

        assert queue._yt_dlp_proxy_cla() == []

    def test_proxy_enabled(self, tmp_path):
        proxy = "socks5h://localhost:10808"

        queue = AudioQueue(
            audio_dir=tmp_path / "audio",
            proxy=proxy,
        )

        assert queue._yt_dlp_proxy_cla() == [
            "--proxy",
            proxy,
        ]


class TestTitleNormalization:

    @pytest.mark.parametrize(
        "title, expected",
        [
            ("Track", "Track"),
            ("  Test Track  ", "Test Track"),
            ("Test   Track", "Test Track"),
            ("Test\tTrack\nName", "Test Track Name"),
            ("", ""),
            ("   ", ""),
            ("Хаски   —   Лимонка", "Хаски — Лимонка"),
        ],
    )
    def test_normalize_title(self, title, expected):
        assert AudioQueue.normalize_title(title) == expected


class TestMediaURL:

    @pytest.mark.parametrize(
        "value, expected",
        [
            (
                "https://music.youtube.com/watch?v=abc",
                "https://www.youtube.com/watch?v=abc",
            ),
            (
                "https://music.youtube.com/watch?v=abc&list=xyz",
                "https://www.youtube.com/watch?v=abc&list=xyz",
            ),
            (
                "https://music.youtube.com:443/watch?v=abc",
                "https://www.youtube.com:443/watch?v=abc",
            ),
            (
                "https://www.youtube.com/watch?v=abc",
                "https://www.youtube.com/watch?v=abc",
            ),
            (
                "https://youtu.be/abc",
                "https://youtu.be/abc",
            ),
            (
                "  https://example.com/audio.mp3  ",
                "https://example.com/audio.mp3",
            ),
            ("Linkin Park Numb", "Linkin Park Numb"),
            ("", ""),
            ("   ", ""),
        ],
    )
    def test_normalize_media_url(self, value, expected):
        assert AudioQueue.normalize_media_url(value) == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            ("https://example.com/audio.mp3", True),
            ("http://example.com", True),
            ("https://youtu.be/abc", True),
            ("Linkin Park Numb", False),
            ("ftp://example.com/audio.mp3", False),
            ("file:///music/track.mp3", False),
            ("https://", False),
            ("", False),
            ("example.com", False),
            ("https://[invalid", False),
        ],
    )
    def test_looks_like_url(self, value, expected):
        assert AudioQueue.looks_like_url(value) is expected


class TestAudioDuration:

    def test_wav_duration(self, wav_file):
        duration = AudioQueue.get_audio_duration(str(wav_file))

        assert duration == pytest.approx(1.0)

    def test_missing_wav_file(self, tmp_path):
        path = tmp_path / "missing.wav"

        assert AudioQueue.get_audio_duration(str(path)) is None

    def test_invalid_wav_file(self, tmp_path):
        path = tmp_path / "invalid.wav"
        path.write_bytes(b"invalid audio")

        assert AudioQueue.get_audio_duration(str(path)) is None

    @pytest.mark.parametrize(
        "output, expected",
        [
            ("120.5\n", 120.5),
            ("0\n", None),
            ("-10\n", None),
            ("", None),
            ("invalid", None),
        ],
    )
    def test_ffprobe_duration(self, output, expected):
        with patch(
            "audio_queue.subprocess.check_output",
            return_value=output,
        ) as mocked:

            result = AudioQueue.get_audio_duration("track.opus")

        assert result == expected
        assert mocked.call_count == 1
        assert mocked.call_args.args[0][0] == "ffprobe"

    def test_ffprobe_not_installed(self):
        with patch(
            "audio_queue.subprocess.check_output",
            side_effect=FileNotFoundError,
        ):
            assert AudioQueue.get_audio_duration("track.opus") is None


class TestPreRollSilence:

    def test_add_silence(self, wav_file, tmp_path):
        output = tmp_path / "output.wav"

        result = AudioQueue.add_silence_to_wav(
            str(wav_file),
            str(output),
            2.0,
        )

        assert result is True
        assert output.exists()

        duration = AudioQueue.get_audio_duration(str(output))

        assert duration == pytest.approx(3.0)

    def test_silence_contains_zero_samples(self, wav_file, tmp_path):
        output = tmp_path / "output.wav"

        AudioQueue.add_silence_to_wav(
            str(wav_file),
            str(output),
            1.0,
        )

        with wave.open(str(output), "rb") as audio:
            silence = audio.readframes(8000)
            original = audio.readframes(8000)

        assert silence == b"\x00" * 16000
        assert original == struct.pack("<h", 1000) * 8000

    def test_zero_silence(self, wav_file, tmp_path):
        output = tmp_path / "output.wav"

        result = AudioQueue.add_silence_to_wav(
            str(wav_file),
            str(output),
            0.0,
        )

        assert result is True
        assert AudioQueue.get_audio_duration(
            str(output)
        ) == pytest.approx(1.0)

    def test_audio_parameters_preserved(self, wav_file, tmp_path):
        output = tmp_path / "output.wav"

        AudioQueue.add_silence_to_wav(
            str(wav_file),
            str(output),
            1.0,
        )

        with (
            wave.open(str(wav_file), "rb") as original,
            wave.open(str(output), "rb") as processed,
        ):
            assert original.getnchannels() == processed.getnchannels()
            assert original.getsampwidth() == processed.getsampwidth()
            assert original.getframerate() == processed.getframerate()

    def test_missing_input_file(self, tmp_path):
        result = AudioQueue.add_silence_to_wav(
            str(tmp_path / "missing.wav"),
            str(tmp_path / "output.wav"),
            1.0,
        )

        assert result is False

    def test_ffmpeg_silence_command(self):
        with patch(
            "audio_queue.subprocess.check_output",
            return_value="",
        ) as mocked:

            result = AudioQueue.add_silence_to_wav(
                "input.opus",
                "output.opus",
                1.5,
            )

        assert result is True

        command = mocked.call_args.args[0]

        assert command[0] == "ffmpeg"
        assert "adelay=1500:all=1" in command
        assert "input.opus" in command
        assert "output.opus" in command

    def test_ffmpeg_failure(self):
        with patch(
            "audio_queue.subprocess.check_output",
            side_effect=FileNotFoundError,
        ):
            result = AudioQueue.add_silence_to_wav(
                "input.opus",
                "output.opus",
                1.0,
            )

        assert result is False
