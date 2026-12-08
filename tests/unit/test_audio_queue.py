
import pytest

from audio_queue import AudioQueue


@pytest.fixture
def audio_queue(tmp_path):
    return AudioQueue(audio_dir=tmp_path / "audio")


class TestAudioQueue:

    def test_initial_state(self, audio_queue):
        assert len(audio_queue.queue) == 0
        assert audio_queue.current is None
        assert audio_queue.loop_mode is False

    def test_audio_directory_created(self, audio_queue):
        assert audio_queue.audio_dir.is_dir()

    def test_add_track(self, audio_queue):
        audio_queue.add_to_queue(
            audio_file="track.opus",
            title="Test Track",
            duration=120.0,
            source_url="https://example.com/track",
        )

        assert len(audio_queue.queue) == 1
        assert audio_queue.queue[0] == {
            "file": "track.opus",
            "title": "Test Track",
            "duration": 120.0,
            "source_url": "https://example.com/track",
            "non_cacheable": False,
        }

    def test_default_track_title(self, audio_queue):
        audio_queue.add_to_queue("track.opus")

        assert audio_queue.queue[0]["title"] == "track.opus"

    def test_non_cacheable_track(self, audio_queue):
        audio_queue.add_to_queue(
            "track.opus",
            non_cacheable=True,
        )

        assert audio_queue.queue[0]["non_cacheable"] is True

    def test_fifo_order(self, audio_queue):
        audio_queue.add_to_queue("first.opus")
        audio_queue.add_to_queue("second.opus")
        audio_queue.add_to_queue("third.opus")

        assert audio_queue.get_next()["file"] == "first.opus"
        assert audio_queue.get_next()["file"] == "second.opus"
        assert audio_queue.get_next()["file"] == "third.opus"

    def test_get_next_sets_current(self, audio_queue):
        audio_queue.add_to_queue("track.opus")

        track = audio_queue.get_next()

        assert audio_queue.current is track
        assert len(audio_queue.queue) == 0

    def test_get_next_empty_queue(self, audio_queue):
        assert audio_queue.get_next() is None
        assert audio_queue.current is None

    def test_get_next_clears_current_when_empty(self, audio_queue):
        audio_queue.add_to_queue("track.opus")
        audio_queue.get_next()

        assert audio_queue.get_next() is None
        assert audio_queue.current is None

    def test_clear_queue(self, audio_queue):
        audio_queue.add_to_queue("first.opus")
        audio_queue.add_to_queue("second.opus")

        audio_queue.clear_queue()

        assert len(audio_queue.queue) == 0

    def test_clear_queue_preserves_current(self, audio_queue):
        audio_queue.add_to_queue("first.opus")
        audio_queue.add_to_queue("second.opus")

        current = audio_queue.get_next()
        audio_queue.clear_queue()

        assert audio_queue.current is current
        assert len(audio_queue.queue) == 0

    def test_toggle_loop(self, audio_queue):
        assert audio_queue.toggle_loop() is True
        assert audio_queue.loop_mode is True

        assert audio_queue.toggle_loop() is False
        assert audio_queue.loop_mode is False

    def test_loop_repeats_current_track(self, audio_queue):
        audio_queue.add_to_queue("first.opus")
        audio_queue.add_to_queue("second.opus")

        current = audio_queue.get_next()
        audio_queue.toggle_loop()

        assert audio_queue.get_current_or_next() is current
        assert len(audio_queue.queue) == 1

    def test_loop_without_current_track(self, audio_queue):
        audio_queue.add_to_queue("track.opus")
        audio_queue.toggle_loop()

        track = audio_queue.get_current_or_next()

        assert track["file"] == "track.opus"
        assert audio_queue.current is track

    def test_disabled_loop_advances_queue(self, audio_queue):
        audio_queue.add_to_queue("first.opus")
        audio_queue.add_to_queue("second.opus")

        audio_queue.get_next()

        assert audio_queue.get_current_or_next()["file"] == "second.opus"

    def test_get_next_ignores_loop_mode(self, audio_queue):
        audio_queue.add_to_queue("first.opus")
        audio_queue.add_to_queue("second.opus")

        audio_queue.get_next()
        audio_queue.toggle_loop()

        assert audio_queue.get_next()["file"] == "second.opus"

    def test_has_source_in_queue(self, audio_queue):
        url = "https://example.com/track"

        audio_queue.add_to_queue(
            "track.opus",
            source_url=url,
        )

        assert audio_queue.has_source(url) is True

    def test_has_source_in_current_track(self, audio_queue):
        url = "https://example.com/track"

        audio_queue.add_to_queue(
            "track.opus",
            source_url=url,
        )
        audio_queue.get_next()

        assert audio_queue.has_source(url) is True

    def test_has_source_missing(self, audio_queue):
        assert audio_queue.has_source(
            "https://example.com/missing"
        ) is False

    @pytest.mark.parametrize("source", ["", None])
    def test_has_source_empty(self, audio_queue, source):
        assert audio_queue.has_source(source) is False
