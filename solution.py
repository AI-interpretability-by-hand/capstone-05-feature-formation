"""Separate feature accessibility from the network's use of the feature."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

HEADER = "split,first,second,nuisance,parity"
SEEDS = (3, 11, 37)
STEPS = (0, 5, 10, 20, 40, 80, 160, 320, 640)


def generate():
    rng = np.random.default_rng(9105)
    rows = []
    for i in range(96):
        for a,b in [(-1,-1), (-1,1), (1,-1), (1,1)]:
            x, y = np.array([a,b]) + rng.normal(0., .12, 2)
            rows.append([int(i >= 64), x,y,rng.normal(0., .4),a*b])
    return np.array(rows)


def init(seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0., .22, (3,10)), rng.normal(0., .15, 10),
            rng.normal(0., .15, 10), np.zeros(1)]


def forward(x, p):
    W, b, v, c = p
    h = np.tanh(x@W + b)
    return h, h@v + c


def step(x, y, p, lr=.15):
    """Use a simultaneous full-batch gradient step on half the mean squared loss."""
    # TASK 1. Compute gradients before changing any parameter, including the readout.
    h, out = forward(x,p)
    residual = (out-y) / len(x)
    dh = np.outer(residual,p[2]) * (1. - h*h)
    grads = [x.T @ dh, dh.sum(0), h.T @ residual, np.array([residual.sum()])]
    return [param-lr*g for param,g in zip(p,grads)]


def probe(h, y, test, penalty=1.):
    """Ridge regression with an unpenalized intercept, fit only on the training split."""
    # TASK 2. Center with training statistics and solve a regularized linear system.
    hc = h - h.mean(0)
    w = np.linalg.solve(hc.T @ hc + penalty*np.eye(h.shape[1]), hc.T @ (y-y.mean()))
    return (test - h.mean(0)) @ w + y.mean()


def trajectory(rows, seed):
    fit, test = rows[rows[:,0] == 0], rows[rows[:,0] == 1]
    x, y, u, v = fit[:,1:-1], fit[:,-1], test[:,1:-1], test[:,-1]
    p = init(seed)
    initial = [a.copy() for a in p]
    frozen = [a.copy() for a in p]
    history = []
    for t in range(max(STEPS)+1):
        if t in STEPS:
            # TASK 3. Compare probe, trained network and a trained readout on frozen features.
            h, _ = forward(x,p)
            q, out = forward(u,p)
            scores = [probe(h,y,q),out,forward(u,frozen)[1]]
            history.append(dict(step=t, **{k:float(np.mean((s-v)**2))
                                           for k,s in zip(("probe","net","frozen"),scores)}))
        if t < max(STEPS):
            p = step(x,y,p)
            frozen = initial[:2] + step(x,y,frozen)[2:]
    return history


def run(rows):
    return {str(s):trajectory(rows,s) for s in SEEDS}

def load():
    return np.loadtxt(ROOT / "data.csv", delimiter=",", skiprows=1)


if __name__ == "__main__":
    print(json.dumps(run(load()), ensure_ascii=False, indent=2, allow_nan=False))
