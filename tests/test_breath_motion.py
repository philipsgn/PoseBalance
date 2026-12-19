"""Synthetic clothing movement, never a physiologic reference."""
import cv2
import numpy as np
import pytest

from web.breathing import ShoulderObserver, TorsoMotion, mirror_pose


def test_mirror_rejects_missing_and_unreliable_points():
    joints, _ = fixture()
    assert mirror_pose(None) is None
    assert mirror_pose(joints)[3:] == [None] * 4
    joints[9] = [.2, .12, .98]
    assert mirror_pose(joints)[5] == [.8, .12]
    joints[5, 0] = np.nan
    assert mirror_pose(joints) is None


def fixture():
    joints = np.zeros((17, 3))
    joints[[0,5,6]] = [[.50,.18,.98],[.32,.39,.98],[.68,.39,.98]]
    rng = np.random.default_rng(12)
    cloth = cv2.GaussianBlur(rng.integers(35,225,(288,384),dtype=np.uint8), (3,3), .6)
    return joints, cloth


def frames(period, n, kind="both", jitter=False):
    joints, cloth = fixture()
    y,x = np.indices(cloth.shape,dtype=np.float32)
    for i in range(n):
        t = i*.23 + (.026*np.sin(i) if jitter else 0)
        f = t%period/period
        expansion = .5-.5*np.cos(np.pi*min(1,3*f,2*(1-f)))
        scale = 1+.048*expansion
        mask = (y > 115) & (y < 244)
        if kind == "chest":
            mask &= y < 183
        if kind == "abdomen":
            mask &= y > 183
        source = np.where(mask,192+(x-192)/scale,x)
        if kind == "translate":
            source = x - 4*expansion
        if kind == "still":
            source = x
        vertical = y
        if kind == "zoom":
            source = 192+(x-192)/scale
            vertical = 144+(y-144)/scale
        if kind == "no_reference":
            cloth[:100] = 120
        pixel = cv2.remap(cloth, source.astype(np.float32), vertical.astype(np.float32), cv2.INTER_LINEAR)
        yield t, cv2.cvtColor(pixel,cv2.COLOR_GRAY2BGR), joints


def run(period, kind):
    shoulder, motion = ShoulderObserver(), TorsoMotion()
    for t,image,joints in frames(period,int((period*4+5)/.23),kind,True):
        cue = shoulder.update(image,joints,t)
        yield t,motion.update(image,joints,t,cue)


@pytest.mark.parametrize("period,kind", [(6,"both"),(12,"both"),(16,"both"),(12,"chest"),(12,"abdomen")])
def test_motion_cycle_period(period,kind):
    tracked = [r for t,r in run(period,kind) if r and r["state"]=="tracking"]
    assert len(tracked) > 10
    assert max(abs(r["period"]-period) for r in tracked) < .8
    if kind != "both":
        assert all(r["band"] == kind for r in tracked)


@pytest.mark.parametrize("kind",["translate","still","zoom","no_reference"])
def test_unreliable_motion_abstains(kind):
    assert not any(r and "period" in r for _,r in run(6,kind))


def test_no_texture_occlusion_or_lost_timing():
    m = TorsoMotion()
    samples = list(frames(6, 110))
    for t,image,j in samples:
        state = m.update(image,j,t,"visible")
    assert state["state"] == "tracking"
    assert m.update(image,j,t+.23,"raised") is None
    assert m.update(image,j,t+.46,"visible") == {"state":"learning"}
    assert m.update(image,j,t+2,"visible") is None
    for k in range(12):
        r = m.update(image*0,j,t+3+k*.2,"visible")
    assert r == {"state":"weak"}
