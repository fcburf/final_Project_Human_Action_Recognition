import os
import sys
import csv
import json
import argparse
import multiprocessing as mproc

import numpy as np
import pandas as pd
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFO_DIR = os.path.join(ROOT, "data", "dataset_info")
SPLIT_DIRS = {
    "train": dict(video=os.path.join(ROOT, "data", "raw_videos"), full=os.path.join(ROOT, "data", "full_keypoints"),
                  out=os.path.join(ROOT, "data", "raw_keypoints"), csv="videos.csv", preview="preview"),
    "test": dict(video=os.path.join(ROOT, "data", "test_videos"), full=os.path.join(ROOT, "data", "test_full_keypoints"),
                 out=os.path.join(ROOT, "data", "test_keypoints"), csv="test_videos.csv", preview="preview_test"),
}

VIDEOS = {
    "squat": [
        "H9GIaOK2vBc", "dVjfUlXK93k", "8WUe1MNvN8Y", "7EowqXGhWXU", "CKcDiJnLaLY", "O3q4X0apJuo",
    ],
    "jumpingjack": [
        "Sur9V0r0VwA", "Q4QnlZs9PqI", "Nm3cNG94bEs", "gKyCtTb_Y3E", "33UV3Jl8wEk", "yg3KQQn3QWg",
    ],
    "lunge": [
        "2f5ryS2YCM8", "NFEMXF4Zwvc", "5vKEoI1GyOo", "Js8InNXNsK4", "dLM7ESPQpiM", "B7VQJiVv3xw",
        "hfFT28d3P5U", "MpfeGnBFEo8",
    ],
}

TEST_VIDEOS = {
    "squat": ["UXTbsLzCHYU", "PlDqgNcJJ2U", "oN0mB5oLXHY", "NFJcRobCdoU"],
    "jumpingjack": ["W8mi0cbyKB0", "bT2iY8IjEU0", "uzZM5VclA2k", "oVD9LVET6EI", "BNbF52zYRIM", "yWJCwSf5iXM"],
    "lunge": ["lZ7sW0sW9K8", "Q3_UY2HUey0", "R1f94dzLd1w", "LPmjFqNlDIw"],
}

KEY = [0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
WIN_SEC = 2.0
GAP_SEC = 1.5
MIN_SEG_SEC = 2.0
THRESH = {"squat": 8.0, "lunge": 8.0, "jumpingjack": 15.0}
MIN_RANGE = {"squat": 55.0, "lunge": 55.0, "jumpingjack": 60.0}
MAX_DEPTH = 110.0
EDGE_TRIM_SEC = 0.3
CLIP_SEC = {"gKyCtTb_Y3E": (3.0, None), "oN0mB5oLXHY": (0.0, 120.0), "NFJcRobCdoU": (35.0, None)}


def download(split, cls, vid):
    from pytubefix import YouTube
    vdir = SPLIT_DIRS[split]["video"]
    os.makedirs(os.path.join(vdir, cls), exist_ok=True)
    path = os.path.join(vdir, cls, vid + ".mp4")
    if os.path.exists(path):
        return path, None
    y = YouTube(f"https://www.youtube.com/watch?v={vid}")
    vs = [s for s in y.streams.filter(file_extension="mp4", only_video=True) if s.resolution]
    vs.sort(key=lambda s: int(s.resolution[:-1]))
    st = next((s for s in vs if int(s.resolution[:-1]) >= 720), vs[-1])
    st.download(output_path=os.path.join(vdir, cls), filename=vid + ".mp4")
    return path, dict(title=y.title, author=y.author, url=f"https://www.youtube.com/watch?v={vid}")


def extract(job):
    split, cls, vid = job
    out = os.path.join(SPLIT_DIRS[split]["full"], cls, vid + ".npz")
    if os.path.exists(out):
        return cls, vid, "cached"
    import mediapipe as mp
    path, info = download(split, cls, vid)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    world, img = [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            world.append([[l.x, -l.y, l.z, l.visibility] for l in res.pose_world_landmarks.landmark])
            img.append([[l.x, l.y, l.visibility] for l in res.pose_landmarks.landmark])
        else:
            world.append(np.full((33, 4), np.nan))
            img.append(np.full((33, 3), np.nan))
    cap.release()
    pose.close()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, world=np.array(world, dtype=np.float32), img=np.array(img, dtype=np.float32), fps=fps,
             info=json.dumps(info or {}))
    return cls, vid, f"{len(world)} frames"


def angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, -1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def rolling_std(x, w):
    s = pd.Series(x).rolling(w, center=True, min_periods=max(2, w // 2)).std()
    return s.to_numpy()


def activity_signal(cls, W, fps):
    w = max(3, int(round(WIN_SEC * fps)))
    kl = angle(W[:, 23], W[:, 25], W[:, 27])
    kr = angle(W[:, 24], W[:, 26], W[:, 28])
    if cls == "squat":
        return np.nanmean(np.stack([rolling_std(kl, w), rolling_std(kr, w)]), axis=0)
    if cls == "lunge":
        return np.nanmax(np.stack([rolling_std(kl, w), rolling_std(kr, w)]), axis=0)
    al = angle(W[:, 23], W[:, 11], W[:, 13])
    ar = angle(W[:, 24], W[:, 12], W[:, 14])
    arms = np.nanmean(np.stack([rolling_std(al, w), rolling_std(ar, w)]), axis=0)
    hipw = np.linalg.norm(W[:, 23] - W[:, 24], axis=-1)
    feet = np.linalg.norm(W[:, 27] - W[:, 28], axis=-1) / (np.nanmedian(hipw) + 1e-6)
    legs = rolling_std(feet, w)
    return np.where(legs > 0.15, arms, 0.0)


def segments_from_mask(mask, fps):
    segs, start = [], None
    for i, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            segs.append([start, i - 1]); start = None
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] - 1 <= GAP_SEC * fps:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if (s[1] - s[0] + 1) >= MIN_SEG_SEC * fps]


def deep_enough(cls, W, seg):
    sl = slice(seg[0], seg[1] + 1)
    kl = angle(W[sl, 23], W[sl, 25], W[sl, 27])
    kr = angle(W[sl, 24], W[sl, 26], W[sl, 28])
    if cls == "jumpingjack":
        x = np.nanmean([angle(W[sl, 23], W[sl, 11], W[sl, 13]), angle(W[sl, 24], W[sl, 12], W[sl, 14])], 0)
        return np.nanpercentile(x, 95) - np.nanpercentile(x, 5) >= MIN_RANGE[cls]
    x = np.nanmean([kl, kr], 0) if cls == "squat" else np.nanmin([kl, kr], 0)
    lo, hi = np.nanpercentile(x, 5), np.nanpercentile(x, 95)
    return (hi - lo) >= MIN_RANGE[cls] and lo <= MAX_DEPTH


def find_segments(cls, vid, split="train"):
    d = np.load(os.path.join(SPLIT_DIRS[split]["full"], cls, vid + ".npz"), allow_pickle=True)
    world, img, fps = d["world"], d["img"], float(d["fps"])
    W = world[..., :3]
    detected = ~np.isnan(img[:, 0, 0])
    I = np.nan_to_num(img, nan=-1.0)
    inframe = np.all((I[:, KEY, 0] > 0.01) & (I[:, KEY, 0] < 0.99) & (I[:, KEY, 1] > 0.01) &
                     (I[:, KEY, 1] < 0.985), axis=1) & detected
    act = activity_signal(cls, W, fps)
    active = np.nan_to_num(act) > THRESH[cls]
    mask = inframe & active
    if vid in CLIP_SEC:
        lo, hi = CLIP_SEC[vid]
        t = np.arange(len(mask)) / fps
        mask &= (t >= (lo or 0)) & (t <= (hi if hi is not None else t[-1]))
    segs = [s for s in segments_from_mask(mask, fps) if deep_enough(cls, W, s)]
    k = int(round(EDGE_TRIM_SEC * fps))
    segs = [[s + k, e - k] for s, e in segs if (e - s + 1 - 2 * k) >= MIN_SEG_SEC * fps]
    return dict(world=world, img=img, fps=fps, inframe=inframe, act=act, segs=segs, info=json.loads(str(d["info"])))


def save_trimmed(cls, vid, r, split="train"):
    rows = []
    for s, e in r["segs"]:
        for f in range(s, e + 1):
            for j in range(33):
                x, y, z, v = r["world"][f, j]
                rows.append([f, j, x, y, z, v])
    out = SPLIT_DIRS[split]["out"]
    os.makedirs(os.path.join(out, cls), exist_ok=True)
    np.savez(os.path.join(out, cls, vid + ".npz"), data=np.array(rows, dtype=float))


def preview(cls, vid, r, out_path, split="train"):
    path = os.path.join(SPLIT_DIRS[split]["video"], cls, vid + ".mp4")
    cap = cv2.VideoCapture(path)
    T, fps = len(r["inframe"]), r["fps"]
    H, Wd = 200, 1200
    bar = np.full((60, Wd, 3), 255, np.uint8)
    for t in range(T):
        x = int(t / T * Wd)
        bar[0:18, x] = (90, 180, 90) if r["inframe"][t] else (200, 200, 200)
    for s, e in r["segs"]:
        cv2.rectangle(bar, (int(s / T * Wd), 22), (int(e / T * Wd), 40), (210, 120, 40), -1)
    for k in range(0, int(T / fps) + 1, max(5, int(T / fps / 12))):
        cv2.putText(bar, f"{k}s", (int(k * fps / T * Wd), 56), 0, 0.4, (60, 60, 60), 1)
    picks = []
    for s, e in r["segs"]:
        picks += list(np.linspace(s, e, 3).astype(int))
    picks = picks[:8] if picks else []
    ims = []
    for f in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, im = cap.read()
        if ok:
            im = cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H))
            cv2.putText(im, f"{f / fps:.1f}s", (5, 20), 0, 0.6, (0, 0, 255), 2)
            ims.append(im)
    cap.release()
    strip = np.hstack(ims) if ims else np.full((H, 300, 3), 255, np.uint8)
    strip = cv2.resize(strip, (Wd, int(strip.shape[0] * Wd / strip.shape[1]))) if strip.shape[1] > Wd else \
        cv2.copyMakeBorder(strip, 0, 0, 0, Wd - strip.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    title = np.full((26, Wd, 3), 255, np.uint8)
    cv2.putText(title, f"[{cls}] {vid}", (5, 19), 0, 0.6, (0, 0, 0), 1)
    ok, buf = cv2.imencode(".jpg", np.vstack([title, bar, strip]))
    with open(out_path, "wb") as f:
        f.write(buf.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "segment", "all"], default="all")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    args = ap.parse_args()
    split = args.split
    D = SPLIT_DIRS[split]
    videos = VIDEOS if split == "train" else TEST_VIDEOS
    jobs = [(split, c, v) for c, vs in videos.items() for v in vs]
    if args.stage in ("extract", "all"):
        with mproc.Pool(args.workers) as pool:
            for cls, vid, msg in pool.imap_unordered(extract, jobs):
                print(f"extracted {cls:11s} {vid}  {msg}", flush=True)

    if args.stage in ("segment", "all"):
        os.makedirs(os.path.join(INFO_DIR, D["preview"]), exist_ok=True)
        table = []
        for _, cls, vid in jobs:
            r = find_segments(cls, vid, split)
            save_trimmed(cls, vid, r, split)
            preview(cls, vid, r, os.path.join(INFO_DIR, D["preview"], f"{cls}_{vid}.jpg"), split)
            fps = r["fps"]
            used = sum(e - s + 1 for s, e in r["segs"])
            seg_txt = "; ".join(f"{s / fps:.1f}-{e / fps:.1f}" for s, e in r["segs"])
            table.append(dict(cls=cls, video_id=vid, url=f"https://www.youtube.com/watch?v={vid}",
                              author=r["info"].get("author", ""), title=r["info"].get("title", ""),
                              fps=round(fps, 2), total_sec=round(len(r["inframe"]) / fps, 1),
                              used_sec=round(used / fps, 1), segments_sec=seg_txt))
            print(f"{cls:11s} {vid}  total={len(r['inframe']) / fps:6.1f}s  used={used / fps:5.1f}s  [{seg_txt}]",
                  flush=True)
        with open(os.path.join(INFO_DIR, D["csv"]), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            w.writeheader(); w.writerows(table)


if __name__ == "__main__":
    main()
