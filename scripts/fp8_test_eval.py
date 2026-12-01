import sys
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p2_create_dataset as p2
import fp3_feature_experiment as E
import fp4_lstm_experiment as L
from fp5_mirror_experiment import mirror

TEST_DIR = ROOT / "data" / "test_keypoints"
OUT = ROOT / "results" / "test"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"

MODELS = {
    "baseline": dict(title="베이스라인 MLP (원래 좌표)", feat=E.f_raw, aug=False, train=E.train_eval),
    "orient": dict(title="MLP + 방향 정규화", feat=E.f_orient, aug=False, train=E.train_eval),
    "lstm_mirror": dict(title="LSTM + 방향 정규화 + 좌우 반전", feat=E.f_orient, aug=True, train=L.train_eval),
    "final": dict(title="최종: MLP + 방향 정규화 + 좌우 반전", feat=E.f_orient, aug=True, train=E.train_eval),
}


def load_test(labels):
    vids = []
    for c, i in labels.items():
        for p in sorted((TEST_DIR / c).glob("*.npz")):
            seqs = p2.create_sequences(p2.load_raw_keypoints(p))
            if seqs:
                vids.append(dict(cls=c, label=i, vid=p.stem, X=np.asarray(seqs, np.float32).reshape(-1, 30, 33, 3)))
    return vids


def main():
    labels, train = E.load_videos()
    names = list(labels)
    test = load_test(labels)
    meta = {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data" / "dataset_info" / "test_videos.csv",
                                                           encoding="utf-8-sig"))}
    print("test videos:", len(test), " windows:", {c: sum(len(v["X"]) for v in test if v["cls"] == c) for c in names})
    yte = np.concatenate([[v["label"]] * len(v["X"]) for v in test])
    vte = np.concatenate([[v["vid"]] * len(v["X"]) for v in test])
    res = {}
    for key, m in MODELS.items():
        Xtr = [m["feat"](v["X"]) for v in train]; ytr = [[v["label"]] * len(v["X"]) for v in train]
        if m["aug"]:
            Xtr += [m["feat"](mirror(v["X"])) for v in train]; ytr += [[v["label"]] * len(v["X"]) for v in train]
        Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr).astype(np.int64)
        Xte = np.concatenate([m["feat"](v["X"]) for v in test])
        accs, vid_accs, cm = [], [], np.zeros((3, 3), int)
        per_video = {v["vid"]: [] for v in test}
        for seed in E.SEEDS:
            pred = m["train"](seed, Xtr, ytr, Xte, len(names))
            accs.append(float((pred == yte).mean()))
            for t, p in zip(yte, pred):
                cm[t, p] += 1
            correct_votes = 0
            for v in test:
                pv = pred[vte == v["vid"]]
                per_video[v["vid"]].append(float((pv == v["label"]).mean()))
                correct_votes += int(np.bincount(pv, minlength=3).argmax() == v["label"])
            vid_accs.append(correct_votes / len(test))
        res[key] = dict(title=m["title"], window_acc_mean=float(np.mean(accs)), window_acc_std=float(np.std(accs)),
                        video_vote_acc_mean=float(np.mean(vid_accs)), runs=accs, confusion=cm.tolist(),
                        per_class=dict(zip(names, (cm.diagonal() / cm.sum(1)).tolist())),
                        per_video={k: float(np.mean(v)) for k, v in per_video.items()})
        print(f"{m['title']:34s} window acc={np.mean(accs):.3f} ± {np.std(accs):.3f}  video vote={np.mean(vid_accs):.3f}  "
              + ", ".join(f"{n}:{res[key]['per_class'][n]:.2f}" for n in names), flush=True)

    json.dump(dict(labels=names, seeds=E.SEEDS, test_videos=[v["vid"] for v in test], results=res),
              open(OUT / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(OUT / "per_video.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "video_id", "author", "windows"] + [MODELS[k]["title"] for k in MODELS])
        for v in test:
            w.writerow([v["cls"], v["vid"], meta.get(v["vid"], {}).get("author", ""), len(v["X"])] +
                       [round(res[k]["per_video"][v["vid"]], 3) for k in MODELS])
    plot(res, names)


def plot(res, names):
    keys = list(res); cols = ["#9a9994", "#2a78d6", "#6250d6", "#1baf7a"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    m = [res[k]["window_acc_mean"] for k in keys]; s = [res[k]["window_acc_std"] for k in keys]
    ax.bar(range(len(keys)), m, yerr=s, capsize=4, color=cols)
    for i in range(len(keys)):
        ax.text(i, m[i] + s[i] + 0.02, f"{m[i]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(keys)), ["베이스라인\nMLP", "MLP\n+방향 정규화", "LSTM\n+방향+반전", "최종 MLP\n+방향+반전"])
    ax.set_ylim(0, 1.1); ax.set_ylabel("테스트 정확도 (30프레임 창, 시드 3)")
    ax.set_title("처음 보는 테스트 영상 14개에서의 정확도", loc="left")
    ax = axes[1]
    cm = np.array(res["final"]["confusion"]); cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Greens", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center",
                    color="white" if cmn[i, j] > .5 else "black", fontsize=9)
    ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
    ax.set_xlabel("예측"); ax.set_ylabel("정답"); ax.set_title("최종 모델 혼동행렬 (시드 3개 합)", loc="left")
    plt.tight_layout(); plt.savefig(OUT / "test_results.png", dpi=150)


if __name__ == "__main__":
    main()
