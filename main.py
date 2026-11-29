import glob
import json
import math
import os
import statistics as st


def med(a):
    return st.median(a)


def mad(a):
    m = med(a)
    return med([abs(x - m) for x in a])


def low_threshold(L):
    """Log value below which a reading is a low (inactive floor) reading, or None."""
    s = sorted(L)
    n = len(s)
    best = None
    for i in range(1, n):
        g = s[i] - s[i - 1]
        if g > math.log(2.2) and i <= 0.7 * n and (best is None or g > best[0]):
            if mad(s[:i]) < 0.5:
                best = (g, (s[i] + s[i - 1]) / 2)
    return None if best is None else best[1]


def split_active(L):
    """Return (active indices, set of low singles inside active periods)."""
    n = len(L)
    th = low_threshold(L)
    low = []
    for i in range(n):
        w = sorted(L[max(0, i - 8):i + 9])
        u = w[int(0.75 * (len(w) - 1))]
        low.append((th is not None and L[i] < th) or L[i] < u - math.log(2.0))
    if not any(low):
        return list(range(n)), set(), None
    act, single = [], set()
    i = 0
    while i < n:
        if not low[i]:
            act.append(i)
            i += 1
            continue
        j = i
        while j < n and low[j]:
            j += 1
        if j - i == 1 and 0 < i and j < n:
            act.append(i)
            single.add(i)
        i = j
    return act, single, th


def remove_glitches(x):
    """Keep mask: drop isolated readings far from their neighbours' median."""
    n = len(x)
    res = []
    for i in range(n):
        nb = [x[k] for k in range(max(0, i - 3), min(n, i + 4)) if k != i]
        res.append(x[i] - med(nb) if nb else 0.0)
    sig = max(1.4826 * mad(res), 0.02)
    cut = max(7 * sig, 0.45)
    return [abs(r) <= cut for r in res]


def drop_transients(x, resumed):
    """Indices of decaying readings right after a restart."""
    n = len(x)
    drop = set()
    for j in resumed:
        if j + 14 > n:
            continue
        ref = med(x[j + 6:j + 14])
        k = j
        while k < min(n, j + 8) and x[k] > ref + math.log(1.12):
            drop.add(k)
            k += 1
    return drop


def bins(t, x, maxbins=300):
    if len(t) <= maxbins:
        return t[:], x[:]
    w = (t[-1] - t[0]) / maxbins
    bt, bx, cur, k = [], [], [], 0
    for ti, xi in zip(t, x):
        kk = int((ti - t[0]) / w)
        if kk != k and cur:
            bt.append(sum(c[0] for c in cur) / len(cur))
            bx.append(med([c[1] for c in cur]))
            cur = []
        k = kk
        cur.append((ti, xi))
    if cur:
        bt.append(sum(c[0] for c in cur) / len(cur))
        bx.append(med([c[1] for c in cur]))
    return bt, bx


def lsq2(rows, y):
    a = b = d = p = q = 0.0
    for (r0, r1), yy in zip(rows, y):
        a += r0 * r0
        b += r0 * r1
        d += r1 * r1
        p += r0 * yy
        q += r1 * yy
    det = a * d - b * b
    if abs(det) < 1e-12:
        return None
    c0 = (p * d - q * b) / det
    c1 = (q * a - p * b) / det
    sse = sum((yy - c0 * r0 - c1 * r1) ** 2 for (r0, r1), yy in zip(rows, y))
    return c0, c1, sse


def grid(t, k=45):
    u = sorted(set(t))
    if len(u) <= k:
        return u
    return [u[int(i * (len(u) - 1) / (k - 1))] for i in range(k)]


def fit_ramp(t, x):
    """Flat a, ramp tau1..tau2, flat b. Returns (sse, tau1, tau2, a, b)."""
    g = grid(t)
    best = None
    for i, t1 in enumerate(g):
        for t2 in g[i:] + [g[-1] + 1e-6]:
            rows = []
            for ti in t:
                if ti <= t1:
                    f = 0.0
                elif ti >= t2:
                    f = 1.0
                else:
                    f = (ti - t1) / (t2 - t1)
                rows.append((1 - f, f))
            r = lsq2(rows, x)
            if r and (best is None or r[2] < best[0]):
                best = (r[2], t1, t2, r[0], r[1])
    return best


def fit_hinge(t, x):
    best = None
    for t1 in grid(t):
        rows = [(1.0, max(0.0, ti - t1)) for ti in t]
        r = lsq2(rows, x)
        if r and (best is None or r[2] < best[0]):
            best = (r[2], t1, r[0], r[1])
    return best


def fit_spike(t, x):
    g = grid(t, 36)
    best = None
    for i, t1 in enumerate(g):
        for t2 in g[i + 1:]:
            lv = [[], [], []]
            for ti, xi in zip(t, x):
                lv[0 if ti < t1 else 1 if ti < t2 else 2].append(xi)
            if min(len(v) for v in lv) < 3:
                continue
            m = [med(v) for v in lv]
            sse = sum((xi - m[0 if ti < t1 else 1 if ti < t2 else 2]) ** 2 for ti, xi in zip(t, x))
            if best is None or sse < best[0]:
                best = (sse, t1, t2, m)
    return best


def tail_departure(ts, xs):
    """Rule C: 2-5 elevated readings at the very end."""
    n = len(xs)
    for k in range(2, 6):
        if n - k < 8:
            continue
        pre = xs[:n - k]
        base = med(pre[-12:])
        sg = max(1.4826 * mad(pre[-20:]), 0.03)
        thr = base + max(0.25, 5 * sg)
        if all(v > thr for v in xs[n - k:]) and pre[-1] < thr and pre[-2] < thr:
            mid = (ts[n - k - 1] + ts[n - k]) / 2
            if ts[-1] - mid < 7:
                return True
    return False


def refine_onset(bt, bx, onset, span):
    """Last time the smoothed series was still inside the early band."""
    n = len(bx)
    sm = [med(bx[max(0, i - 2):i + 3]) for i in range(n)]
    lim = min(onset, bt[0] + 0.3 * span)
    pre = [sm[i] for i in range(n) if bt[i] <= lim]
    if len(pre) < 4:
        return onset
    pm = med(pre)
    fin = med(sm[-max(3, n // 8):])
    hi = max(max(pre) + 0.02, pm + 0.1 * (fin - pm))
    k = n - 1
    while k >= 0 and sm[k] > hi:
        k -= 1
    if k < 0 or k >= n - 1:
        return onset
    return bt[k]


def classify(T, V):
    L = [math.log(v) for v in V]
    act, single, th = split_active(L)
    if len(act) < 15:
        return "insufficient_data", None
    ta = [T[i] for i in act]
    if ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    xa = [L[i] for i in act]
    keep = remove_glitches(xa)
    for q, i in enumerate(act):
        if i in single:
            keep[q] = False
    qs = [q for q in range(len(act)) if keep[q]]
    ts = [ta[q] for q in qs]
    xs = [xa[q] for q in qs]
    if len(xs) < 15:
        return "insufficient_data", None
    resumed = []
    inact = set(range(len(L))) - set(act)
    for a in range(1, len(qs)):
        i0, i1 = act[qs[a - 1]], act[qs[a]]
        if i1 - i0 > 1 and any(k in inact for k in range(i0 + 1, i1)):
            resumed.append(a)
    if tail_departure(ta, xa) or tail_departure(ts, xs):
        return "insufficient_data", None
    dr = drop_transients(xs, resumed)
    ts2 = [v for i, v in enumerate(ts) if i not in dr]
    xs2 = [v for i, v in enumerate(xs) if i not in dr]
    if len(xs2) >= 15:
        ts, xs = ts2, xs2
    bt, bx = bins(ts, xs)
    nb = len(bx)
    m0 = med(bx)
    sse0 = sum((v - m0) ** 2 for v in bx)
    ramp = fit_ramp(bt, bx)
    hinge = fit_hinge(bt, bx)
    spike = fit_spike(bt, bx)
    sig = max(math.sqrt(min(ramp[0], hinge[0], spike[0] if spike else 1e9) / nb), 0.01)

    def gain(s):
        return nb * math.log(max(sse0, 1e-12) / max(s, 1e-12))

    if spike:
        s_sse, t1, t2, m = spike
        up = m[1] - m[0]
        rec = m[1] - m[2]
        if up > 0.22 and rec > 0.55 * up and gain(s_sse) > 25 and abs(m[2] - m[0]) < 0.55 * up:
            return "spike_recovery", t1
    r_gain = gain(ramp[0])
    h_gain = gain(hinge[0])
    if max(r_gain, h_gain) < 25:
        return "no_change", None
    tot = ramp[4] - ramp[3]
    total_h = hinge[3] * (bt[-1] - hinge[1])
    if max(abs(tot), abs(total_h)) < 0.17 or (tot < 0 and total_h < 0):
        return "no_change", None
    t0, t9 = bt[0], bt[-1]
    span = t9 - t0
    plat = [a for a in bt if a >= ramp[2]]
    rising = not (len(plat) >= 5 and plat[-1] - plat[0] >= max(7.0, 0.08 * span))
    if not rising:
        px = [b for a, b in zip(bt, bx) if a >= ramp[2]]
        mt = sum(plat) / len(plat)
        mx = sum(px) / len(px)
        den = sum((a - mt) ** 2 for a in plat)
        sl = sum((a - mt) * (b - mx) for a, b in zip(plat, px)) / den
        resid = math.sqrt(sum((b - mx - sl * (a - mt)) ** 2 for a, b in zip(plat, px)) / max(len(px) - 2, 1))
        if sl * (plat[-1] - plat[0]) > max(0.1 * abs(tot), 0.05) and sl * math.sqrt(den) > 3 * max(resid, 0.01):
            rising = True
    if rising:
        label = "sustained_rise"
        base_on = hinge[1] if h_gain > r_gain - 10 else ramp[1]
    else:
        label = "step_stable"
        base_on = ramp[1]
    onset = refine_onset(bt, bx, base_on, span)
    pre = [a for a in ts if a < onset]
    post = [a for a in ts if a >= onset]
    if len(pre) < 6 or len(post) < 7 or (post[-1] - post[0]) < 14 or (pre[-1] - pre[0]) < 10:
        return "insufficient_data", None
    return label, onset


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for p in glob.glob(os.path.join(ind, "*.in")):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            with open(p, encoding="utf-8") as f:
                d = json.loads(f.readline())
            T, V = d["timestamps"], d["values"]
            lab, on = classify(T, V)
        except Exception:
            lab, on = "no_change", None
            T = [0.0]
        if on is not None:
            on = min(max(float(on), T[0]), T[-1])
        with open(os.path.join(outd, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": on}) + "\n")


if __name__ == "__main__":
    main()
