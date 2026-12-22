"""Aggregate pilot results + SAFE-style probe sanity check.
Probe: logistic regression on per-step hidden states, label = episode failed.
Evaluated leave-one-task-out (SAFE's unseen-task protocol), scored by the
running max of the per-step failure score, at several fractions of the episode.
"""
import glob, json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

rows = []
for f in glob.glob("/content/out/w*/summary.json"):
    rows += json.load(open(f))
rows.sort(key=lambda r: (r["task"], r["ep"]))
n = len(rows)
succ = np.array([r["success"] for r in rows])
print(f"episodes={n} success={succ.mean():.3f}")
for t in sorted({r["task"] for r in rows}):
    rr = [r for r in rows if r["task"] == t]
    print(f"  task{t}: {sum(r['success'] for r in rr)}/{len(rr)}")
print("mean ctrl_hz (5 parallel workers):", round(np.mean([r["ctrl_hz"] for r in rows]), 2),
      "| mean inf_ms:", round(np.mean([r["inf_ms"] for r in rows]), 1),
      "| mean wall_s/ep:", round(np.mean([r["wall_s"] for r in rows]), 1),
      "| mean steps:", round(np.mean([r["steps"] for r in rows]), 1))

feats = {}
for r in rows:
    w = [d for d in glob.glob("/content/out/w*") if glob.glob(f"{d}/feat_t{r['task']}_e{r['ep']}.npy")]
    feats[(r["task"], r["ep"])] = np.load(f"{w[0]}/feat_t{r['task']}_e{r['ep']}.npy").astype(np.float32)

tasks = sorted({r["task"] for r in rows})
fracs = [0.25, 0.5, 0.75, 1.0]
scores = {fr: [] for fr in fracs}
labels = []
for held in tasks:
    tr = [r for r in rows if r["task"] != held]
    te = [r for r in rows if r["task"] == held]
    X = np.concatenate([feats[(r["task"], r["ep"])] for r in tr])
    y = np.concatenate([np.full(len(feats[(r["task"], r["ep"])]), 1 - r["success"]) for r in tr])
    if len(set(y)) < 2:
        continue
    pca = PCA(64).fit(X)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(pca.transform(X), y)
    for r in te:
        s = clf.predict_proba(pca.transform(feats[(r["task"], r["ep"])]))[:, 1]
        run_max = np.maximum.accumulate(s)
        for fr in fracs:
            scores[fr].append(run_max[max(0, int(fr * len(s)) - 1)])
        labels.append(1 - r["success"])
labels = np.array(labels)
print(f"probe (leave-one-task-out), n={len(labels)}, failures={labels.sum()}")
if 0 < labels.sum() < len(labels):
    for fr in fracs:
        print(f"  AUROC @ {int(fr*100)}% of episode: {roc_auc_score(labels, scores[fr]):.3f}")
