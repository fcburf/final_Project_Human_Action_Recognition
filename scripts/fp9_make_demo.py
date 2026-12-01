import sys
import csv
import shutil
import tempfile
import subprocess
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
TEST_VIDEOS = ROOT / "data" / "test_videos"
OUT = ROOT / "results" / "demo"
OUT.mkdir(parents=True, exist_ok=True)
W, H, FPS = 1280, 720, 30

CLIPS = [
    ("squat", "UXTbsLzCHYU", 6.0, 26.0, "Unseen video 1/4  -  squat"),
    ("jumpingjack", "uzZM5VclA2k", 2.0, 20.0, "Unseen video 2/4  -  jumping jack"),
    ("lunge", "lZ7sW0sW9K8", 0.0, 20.0, "Unseen video 3/4  -  lunge"),
    ("lunge", "Q3_UY2HUey0", 0.0, 21.0, "Unseen video 4/4  -  lunge (failure case: side view, predicted as squat)"),
]


def card(lines, sec):
    img = np.full((H, W, 3), 25, np.uint8)
    y = H // 2 - 40 * (len(lines) - 1)
    for i, (txt, scale, color) in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(txt, 0, scale, 2)
        cv2.putText(img, txt, ((W - tw) // 2, y + i * 80), 0, scale, color, 2, cv2.LINE_AA)
    return [img] * int(sec * FPS)


def letterbox(f):
    h, w = f.shape[:2]; s = min(W / w, H / h)
    f = cv2.resize(f, (int(w * s), int(h * s)))
    out = np.zeros((H, W, 3), np.uint8)
    y0, x0 = (H - f.shape[0]) // 2, (W - f.shape[1]) // 2
    out[y0:y0 + f.shape[0], x0:x0 + f.shape[1]] = f
    return out


def main():
    tmpdir = Path(tempfile.mkdtemp())
    frames = card([("Human Action Recognition  -  Demo", 1.4, (255, 255, 255)),
                   ("Classes:  SQUAT  /  JUMPING JACK  /  LUNGE", 1.0, (200, 200, 200)),
                   ("MediaPipe 3D keypoints  ->  MLP (orientation norm. + mirror aug.)", 0.8, (160, 160, 160)),
                   ("All clips below were NOT used for training", 0.8, (120, 220, 120))], 4)
    for cls, vid, s, e, title in CLIPS:
        out = tmpdir / f"{vid}.mp4"
        subprocess.run([PY, "-X", "utf8", "-W", "ignore", str(ROOT / "scripts" / "fp7_predict_video.py"),
                        "--video", str(TEST_VIDEOS / cls / f"{vid}.mp4"), "--label", cls,
                        "--start", str(s), "--end", str(e), "--out", str(out)], check=True,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.copy(out.with_suffix(".csv"), OUT / f"demo_{vid}.csv")
        frames += card([(title, 0.9, (255, 255, 255))], 1.5)
        cap = cv2.VideoCapture(str(out)); src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        clip = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            clip.append(letterbox(f))
        cap.release()
        idx = np.round(np.arange(0, len(clip), src_fps / FPS)).astype(int)
        for i in idx[idx < len(clip)]:
            fr = clip[i].copy()
            cv2.rectangle(fr, (0, H - 40), (W, H), (25, 25, 25), -1)
            cv2.putText(fr, title, (20, H - 13), 0, 0.7, (230, 230, 230), 2, cv2.LINE_AA)
            frames.append(fr)
    frames += card([("End of demo", 1.2, (255, 255, 255))], 2)

    tmp = tmpdir / "demo.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    final = OUT / "demo_video.mp4"
    shutil.move(str(tmp), str(final))
    print(f"saved {final}  ({len(frames) / FPS:.1f} s)")


if __name__ == "__main__":
    main()
