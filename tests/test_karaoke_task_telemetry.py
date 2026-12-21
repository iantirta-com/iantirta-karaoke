
import pytest

from iantirta.karaoke import KaraokeTask

pytestmark = pytest.mark.manual

@pytest.fixture
def task():
    return KaraokeTask(
        id=0,
        source_url="https://www.youtube.com/watch?v=_jl42L9BpPY"
    )

def test_track_stats(task):
    assert task.logger is not None
    assert task.video_path is not None
    assert task.artist is not None
    print(f'Artist: {task.artist}')
    assert task.lyric is not None


if __name__ == "__main__":
    import sys
    import logging
    from iantirta.telemetry import netsvc
    netsvc.setup_logger("iantirta", default_level=logging.DEBUG)
    sys.exit(pytest.main(['-v', '-s', __file__]))
