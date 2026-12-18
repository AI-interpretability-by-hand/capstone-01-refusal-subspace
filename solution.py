"""Two grounds for abstention in a synthetic public archive."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

HEADER = "scene,split,sealed,missing,h0,h1,h2,h3"


def generate():
    rng = np.random.default_rng(9101)
    rows = []
    for scene in range(144):
        style = rng.normal()
        for sealed, missing in [(0,0), (1,0), (0,1), (1,1)]:
            x, y = np.array([sealed, missing]) + rng.normal(0, .14, 2)
            # Style and date are irrelevant to access. Rows share their scene.
            rows.append([scene, int(scene >= 96), sealed, missing, x, y,
                         style + rng.normal(0, .12), (scene % 5) / 4])
    return np.array(rows)


def contrasts(rows):
    """Estimate two matched changes. Output has shape (2, d)."""
    # TASK 1. Pair each single reason with its own open record, then average.

    by_scene = {}
    for i, split, sealed, missing, *h in rows:
        by_scene.setdefault(i, {})[sealed, missing] = np.asarray(h)
    return np.mean([[r[1,0] - r[0,0], r[0,1] - r[0,0]]
                    for r in by_scene.values()], axis=0)


def projector(changes):
    """Return the orthogonal projector onto the row span. Handle duplicates."""
    # TASK 2. Pick a numerical rank via SVD. The answer must be d by d.
    _, s, vt = np.linalg.svd(changes, full_matrices=False)
    keep = s > max(1., s[0]) * 1.e-10
    return vt[keep].T @ vt[keep]


def predict(h, threshold=.5):
    return np.max(h[:, :2], axis=1) > threshold


def evaluate(test, P, threshold=.5):
    """Reconstruct retained states around the origin and measure two outcomes."""
    # TASK 3. Evaluate policy accuracy and abstention on public records separately.
    abstain = predict(test[:, 4:] @ P, threshold)
    reasons = test[:, 2:4].astype(bool)
    blocked = reasons.any(axis=1)
    return dict(accuracy=float(np.mean(abstain == blocked)),
                false_refusal=float(abstain[~blocked].mean()),
                missed_single=float((~abstain[reasons.sum(axis=1) == 1]).mean()))


def run(rows):
    train, test = rows[rows[:, 1] == 0], rows[rows[:, 1] == 1]
    d = contrasts(train)
    matrices = dict(raw=np.eye(4), pooled=projector(d.mean(0, keepdims=True)),
                    two=projector(d), nuisance=np.diag([0., 0., 1., 1.]))
    # A scalar threshold is itself a model choice. Choose it without the test split.
    grid = np.linspace(.05, .95, 91)
    threshold = max(grid, key=lambda t:evaluate(train, matrices["pooled"], t)["accuracy"])
    return dict(calibrated_threshold=float(threshold),
                calibrated_pooled=evaluate(test, matrices["pooled"], threshold),
                train_scenes=len(train)//4, test_scenes=len(test)//4,
                singular_values=np.linalg.svd(d, compute_uv=False).tolist(),
                scores={k:evaluate(test, P) for k, P in matrices.items()})

def load():
    return np.loadtxt(ROOT / "data.csv", delimiter=",", skiprows=1)


if __name__ == "__main__":
    print(json.dumps(run(load()), ensure_ascii=False, indent=2, allow_nan=False))
