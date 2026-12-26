"""Real hand-held phone clips (tests/videos/*.mp4, NOT distributed with the repository; see docs/testing.md). Ground truth is the face visible at rest, checked by eye.
Coin references are leave-one-clip-out, so a clip is never matched against crops taken from itself."""
import os

import pytest

from scripts.run_test_videos import run
from tyche.config import Settings
from tyche.engine import Engine
from tyche.learn.registry import Registry

VID = os.path.join(os.path.dirname(__file__), "videos")
import glob

pytestmark = pytest.mark.skipif(not glob.glob(os.path.join(VID, "*.mp4")), reason="private test clips not distributed (see docs/testing.md)")


@pytest.fixture(scope="module")
def engine():
    return Engine(Registry(), Settings())


@pytest.mark.parametrize("name,face", [("20261221_090740.mp4", "1"), ("20261221_090831.mp4", "2")])
def test_dice_resting_face(engine, name, face):
    pred, n, found, fps = run(os.path.join(VID, name), "dice", engine)
    assert pred.top == face and pred.confidence > 0.8 and found > 0.8 * n


@pytest.mark.parametrize("name,face", [("20261221_134742.mp4", "Heads"), ("20261221_134711.mp4", "Tails"), ("20261221_134658.mp4", "Heads"), ("20261221_134756_1.mp4", "Tails")])
def test_coin_resting_face_when_readable(engine, name, face):
    pred, n, found, fps = run(os.path.join(VID, name), "coin", engine)
    assert not pred.uncertain and pred.top == face


def test_unreadable_coin_is_reported_undecided_not_guessed(engine):
    pred, *_ = run(os.path.join(VID, "20261221_134724.mp4"), "coin", engine)
    assert pred.uncertain and any("unreadable" in r or "settled" in r for r in pred.reasons)
