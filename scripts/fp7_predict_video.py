import os
import sys
import csv
import json
import shutil
import argparse
import tempfile
from pathlib import Path

import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP
from fp3_feature_experiment import f_orient
from utils.viser_test import POSE_CONNECTIONS

CKPT = ROOT / "checkpoints" / "final_mlp.pth"
META = ROOT / "checkpoints" / "final_mlp.json"
OUT_DIR = ROOT / "results" / "demo"
SMOOTH = 10
MOTION_TH = 0.003
CONF_TH = 0.6
DISPLAY = {"squat": "SQUAT", "jumpingjack": "JUMPING JACK", "lunge": "LUNGE"}
COLORS = {"squat": (214, 120, 42), "jumpingjack": (52, 104, 235), "lunge": (122, 175, 27)}


def extract(video, start, end):
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    frames, world, img = [], [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / fps; i += 1
        if t < start or (end is not None and t > end):
            continue
        r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        frames.append(f)
        if r.pose_world_landmarks:
            world.append([[l.x, -l.y, l.z] for l in r.pose_world_landmarks.landmark])
            img.append([[l.x, l.y] for l in r.pose_landmarks.landmark])
        else:
            world.append(np.full((33, 3), np.nan)); img.append(np.full((33, 2), np.nan))
    cap.release(); pose.close()
    return frames, np.array(world, np.float32), np.array(img, np.float32), fps


def predict(world, model, seq_len):
    T = len(world)
    probs = np.full((T, model.network[-1].out_features), np.nan, np.float32)
    ok = ~np.isnan(world[:, 0, 0])
    idx = [t for t in range(seq_len - 1, T) if ok[t - seq_len + 1:t + 1].all()]
    motion = np.full(T, np.nan, np.float32)
    if idx:
        X = np.stack([world[t - seq_len + 1:t + 1] for t in idx])
        with torch.no_grad():
            p = torch.softmax(model(torch.tensor(f_orient(X))), 1).numpy()
        probs[idx] = p
        motion[idx] = np.linalg.norm(np.diff(X[:, :, 11:], axis=1), axis=-1).mean((1, 2))
    smooth = np.full_like(probs, np.nan)
    idle = np.zeros(T, bool)
    for t in range(T):
        sl = slice(max(0, t - SMOOTH + 1), t + 1)
        recent = probs[sl]; keep = ~np.isnan(recent[:, 0])
        if keep.any() and ok[t]:
            smooth[t] = recent[keep].mean(0)
            idle[t] = np.nanmean(motion[sl]) < MOTION_TH
    return smooth, idle


def state_of(prob, idle, names):
    if np.isnan(prob[0]):
        return "detecting"
    if idle:
        return "no_action"
    if prob.max() < CONF_TH:
        return "uncertain"
    return names[int(np.argmax(prob))]


def draw(frame, pts, prob, idle, names, gt):
    h, w = frame.shape[:2]
    s = min(w, h) / 720
    out = frame.copy()
    if not np.isnan(pts[0, 0]):
        P = (pts * [w, h]).astype(int)
        for a, b in POSE_CONNECTIONS:
            cv2.line(out, tuple(P[a]), tuple(P[b]), (255, 255, 255), max(2, int(4 * s)), cv2.LINE_AA)
        for p in P[11:]:
            cv2.circle(out, tuple(p), max(2, int(4 * s)), (40, 200, 255), -1, cv2.LINE_AA)
    bh = int(150 * s)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bh), (20, 20, 20), -1)
    out = cv2.addWeighted(overlay, 0.6, out, 0.4, 0)
    st = state_of(prob, idle, names)
    if st in ("detecting", "no_action", "uncertain"):
        txt = {"detecting": "detecting...", "no_action": "NO ACTION", "uncertain": "UNCERTAIN"}[st]
        cv2.putText(out, txt, (int(20 * s), int(60 * s)), 0, 1.4 * s, (200, 200, 200), max(2, int(3 * s)),
                    cv2.LINE_AA)
    else:
        k = names.index(st)
        cv2.putText(out, f"{DISPLAY[st]}  {prob[k] * 100:.0f}%", (int(20 * s), int(60 * s)), 0, 1.6 * s,
                    COLORS[st], max(2, int(4 * s)), cv2.LINE_AA)
    if not np.isnan(prob[0]):
        for i, n in enumerate(names):
            y = int((85 + i * 20) * s); x0 = int(20 * s); bw = int(220 * s)
            cv2.rectangle(out, (x0, y), (x0 + bw, y + int(14 * s)), (80, 80, 80), -1)
            cv2.rectangle(out, (x0, y), (x0 + int(bw * prob[i]), y + int(14 * s)), COLORS[n], -1)
            cv2.putText(out, DISPLAY[n], (x0 + bw + int(10 * s), y + int(13 * s)), 0, 0.5 * s, (230, 230, 230),
                        max(1, int(1.5 * s)), cv2.LINE_AA)
        if gt and st in names:
            right = st == gt
            txt = f"GT: {DISPLAY[gt]}  " + ("OK" if right else "WRONG")
            fs, th = 0.8 * s, max(2, int(2 * s))
            (tw, _), _ = cv2.getTextSize(txt, 0, fs, th)
            x_min = int(20 * s) + int(220 * s) + int(140 * s)
            if w - tw - int(20 * s) < x_min:
                fs *= max(0.4, (w - x_min - int(20 * s)) / tw); (tw, _), _ = cv2.getTextSize(txt, 0, fs, th)
            cv2.putText(out, txt, (w - tw - int(20 * s), int(138 * s)), 0, fs,
                        (90, 220, 90) if right else (60, 60, 240), th, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--label", choices=list(DISPLAY), default=None, help="ground-truth class (optional)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    meta = json.load(open(META, encoding="utf-8"))
    names = [n for n, _ in sorted(meta["labels"].items(), key=lambda kv: kv[1])]
    model = ActionMLP(input_size=meta["input_size"], num_classes=len(names))
    model.load_state_dict(torch.load(CKPT, map_location="cpu")); model.eval()

    video = Path(args.video)
    frames, world, img, fps = extract(video, args.start, args.end)
    prob, idle = predict(world, model, meta["seq_length"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else OUT_DIR / f"{video.stem}_pred.mp4"
    h, w = frames[0].shape[:2]
    tmp = Path(tempfile.gettempdir()) / "fp7_tmp_out.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f, pts, p, i in zip(frames, img, prob, idle):
        vw.write(draw(f, pts, p, i, names, args.label))
    vw.release()
    shutil.move(str(tmp), str(out_path))

    states = np.array([state_of(p, i, names) for p, i in zip(prob, idle)])
    with open(out_path.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["frame", "time_sec", "state"] + [f"p_{n}" for n in names])
        for t in range(len(prob)):
            wr.writerow([t, round(args.start + t / fps, 3), states[t]] +
                        [("" if np.isnan(v) else round(float(v), 4)) for v in prob[t]])
    print(f"video: {video.name}  frames={len(frames)}")
    for st in ["detecting", "no_action", "uncertain"] + names:
        print(f"  {st:12s} {np.mean(states == st) * 100:5.1f}% of frames")
    act = np.isin(states, names)
    if args.label and act.any():
        print(f"  accuracy vs GT ({args.label}) on action frames: {np.mean(states[act] == args.label) * 100:.1f}%")
    print("saved", out_path)


if __name__ == "__main__":
    main()
