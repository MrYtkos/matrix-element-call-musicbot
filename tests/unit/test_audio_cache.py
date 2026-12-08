
import os

import pytest

from audio_queue import AudioQueue


@pytest.fixture
def audio_dir(tmp_path):
    directory = tmp_path / "audio"
    directory.mkdir()
    return directory


def create_audio_file(directory, name, size=100, mtime=None):
    path = directory / name
    path.write_bytes(b"\x00" * size)

    if mtime is not None:
        os.utime(path, (mtime, mtime))

    return path


class TestAudioCache:

    def test_default_cache_mode(self, audio_dir):
        queue = AudioQueue(audio_dir=audio_dir)

        assert queue.cache_mode == "size_lru"

    def test_invalid_cache_mode(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_mode="invalid",
        )

        assert queue.cache_mode == "size_lru"

    def test_negative_cache_limit(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_max_bytes=-100,
        )

        assert queue.cache_max_bytes == 0

    @pytest.mark.parametrize(
        "extension",
        [".wav", ".mp3", ".ogg", ".m4a", ".opus"],
    )
    def test_supported_audio_extensions(
        self, audio_dir, extension
    ):
        queue = AudioQueue(audio_dir=audio_dir)
        path = create_audio_file(
            audio_dir, f"track{extension}"
        )

        assert queue._is_cache_audio_path(path) is True

    @pytest.mark.parametrize(
        "filename",
        [
            "track.txt",
            "track.json",
            "track.opus.part",
            "track_temp.opus",
        ],
    )
    def test_ignored_cache_files(
        self, audio_dir, filename
    ):
        queue = AudioQueue(audio_dir=audio_dir)
        path = create_audio_file(audio_dir, filename)

        assert queue._is_cache_audio_path(path) is False

    def test_nonexistent_file_ignored(self, audio_dir):
        queue = AudioQueue(audio_dir=audio_dir)

        assert queue._is_cache_audio_path(
            audio_dir / "missing.opus"
        ) is False

    def test_delete_cached_file(self, audio_dir):
        queue = AudioQueue(audio_dir=audio_dir)
        path = create_audio_file(audio_dir, "track.opus")

        assert queue._delete_file(str(path)) is True
        assert not path.exists()

    def test_delete_removes_cache_entry(self, audio_dir):
        queue = AudioQueue(audio_dir=audio_dir)
        path = create_audio_file(audio_dir, "track.opus")
        url = "https://example.com/track"

        queue.download_cache[url] = {
            "file": str(path),
            "music_duration": 120.0,
        }

        queue._delete_file(str(path))

        assert url not in queue.download_cache
        assert not path.exists()

    def test_cannot_delete_outside_audio_dir(
        self, audio_dir, tmp_path
    ):
        queue = AudioQueue(audio_dir=audio_dir)
        path = create_audio_file(
            tmp_path, "external.opus"
        )

        assert queue._delete_file(str(path)) is False
        assert path.exists()

    def test_lru_removes_oldest_file(self, audio_dir):
        old = create_audio_file(
            audio_dir, "old.opus", size=100, mtime=1000
        )
        new = create_audio_file(
            audio_dir, "new.opus", size=100, mtime=2000
        )

        AudioQueue(
            audio_dir=audio_dir,
            cache_max_bytes=100,
        )

        assert not old.exists()
        assert new.exists()

    def test_lru_preserves_current_track(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_max_bytes=100,
        )

        current = create_audio_file(
            audio_dir, "current.opus", mtime=1000
        )
        unused = create_audio_file(
            audio_dir, "unused.opus", mtime=2000
        )

        queue.add_to_queue(str(current))
        queue.get_next()
        queue._enforce_size_limit()

        assert current.exists()
        assert not unused.exists()

    def test_lru_preserves_queued_track(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_max_bytes=100,
        )

        queued = create_audio_file(
            audio_dir, "queued.opus", mtime=1000
        )
        unused = create_audio_file(
            audio_dir, "unused.opus", mtime=2000
        )

        queue.add_to_queue(str(queued))
        queue._enforce_size_limit()

        assert queued.exists()
        assert not unused.exists()

    def test_zero_limit_disables_eviction(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_max_bytes=0,
        )

        path = create_audio_file(audio_dir, "track.opus")

        queue._enforce_size_limit()

        assert path.exists()

    def test_never_delete_mode(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_mode="never_delete",
            cache_max_bytes=1,
        )

        path = create_audio_file(audio_dir, "track.opus")

        queue._enforce_size_limit()
        queue.maybe_delete_track_file(
            {"file": str(path)},
            trigger="after_playback",
        )
        queue.cleanup_on_shutdown()

        assert path.exists()

    def test_always_delete_after_playback(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_mode="always_delete",
            cache_delete_after_playback=True,
        )

        path = create_audio_file(audio_dir, "track.opus")

        queue.maybe_delete_track_file(
            {"file": str(path)},
            trigger="after_playback",
        )

        assert not path.exists()

    def test_preserve_file_after_playback(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_mode="always_delete",
            cache_delete_after_playback=False,
        )

        path = create_audio_file(audio_dir, "track.opus")

        queue.maybe_delete_track_file(
            {"file": str(path)},
            trigger="after_playback",
        )

        assert path.exists()

    def test_non_cacheable_track_deleted(self, audio_dir):
        queue = AudioQueue(audio_dir=audio_dir)
        path = create_audio_file(audio_dir, "track.opus")

        queue.maybe_delete_track_file(
            {
                "file": str(path),
                "non_cacheable": True,
            },
            trigger="after_playback",
        )

        assert not path.exists()

    def test_in_use_file_not_deleted(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_mode="always_delete",
        )

        path = create_audio_file(audio_dir, "track.opus")

        queue.add_to_queue(str(path))
        track = queue.get_next()

        queue.maybe_delete_track_file(
            track,
            trigger="after_playback",
        )

        assert path.exists()

    def test_cleanup_on_shutdown(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_mode="always_delete",
            cache_delete_on_shutdown=True,
        )

        first = create_audio_file(audio_dir, "first.opus")
        second = create_audio_file(audio_dir, "second.mp3")
        ignored = create_audio_file(audio_dir, "config.txt")

        queue.cleanup_on_shutdown()

        assert not first.exists()
        assert not second.exists()
        assert ignored.exists()

    def test_shutdown_cleanup_disabled(self, audio_dir):
        queue = AudioQueue(
            audio_dir=audio_dir,
            cache_mode="always_delete",
            cache_delete_on_shutdown=False,
        )

        path = create_audio_file(audio_dir, "track.opus")

        queue.cleanup_on_shutdown()

        assert path.exists()
