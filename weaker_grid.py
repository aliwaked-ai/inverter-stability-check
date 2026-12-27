"""Can you still trust a learned stability check for an inverter when the grid gets weaker?

After a fault, an inverter either locks back onto the grid or slips. A small neural network can learn which one it will be, and it
can come with two kinds of guarantee. Statistics: at most 1% of the unsafe cases pass, judged on earlier cases. Proof: the network
gives a number that has to fall until the inverter is at rest, and the computer checks box by box that the equations make it fall.
Each check is built as usual and also prepared for a weaker grid. All are tested on a detailed model of the inverter.

Run:   python weaker_grid.py        about half an hour
Needs: numpy, pandas, scipy, numba, scikit-learn
"""
import warnings
import numba, numpy as np, pandas as pd
from scipy.linalg import solve_continuous_lyapunov
from sklearn.neural_network import MLPClassifier, MLPRegressor
warnings.filterwarnings("ignore")

KP, KI, W0 = 92., 4232., 2 * np.pi * 50                    # gains of the phase-locked loop (textbook rule, settles in 100 ms) and grid frequency
WN = KI ** .5; A, B = KP / WN, WN / W0                     # natural speed of the loop, and the only two numbers the simple model needs

# Conditions: true grid strength (short-circuit ratio), believed strength / true strength, control delays / usual delays. Drawn evenly from these ranges
TODAY, WEAKER = ((3, 6), (1, 1), (1, 1)), ((1.5, 3), (1, 1), (1, 1))
MIXED = (1.5, 6), (.9, 1.1), (.8, 1.2)                     # everything that a prepared check should expect
CORNER = (1.5, 3), (1.1, 1.1), (1.2, 1.2)                  # the hardest part of it: the grid is weaker than believed and the control is slow
TESTS = {"today's grid": TODAY, "weaker grid": WEAKER, "all mixed": MIXED, "hardest corner": CORNER}
TESTS |= {f"grid {w}% weaker than believed": ((1.5, 3), (1 + w / 100,) * 2, (1, 1)) for w in (5, 10, 15, 20)}
TESTS |= {f"control {k}% slower": ((1.5, 3), (1, 1), (1 + k / 100,) * 2) for k in (10, 20, 30, 40, 50, 60)}

PROMISE, DELAY = .01, 2.                                   # share of unsafe cases that may pass; largest delay term that the prepared proof covers (hand estimate 1.3)
SLICES = np.linspace(np.arcsin(1 / 7), np.arcsin(1 / 1.4), 21)      # the proof covers grid strengths from 1.4 to 7, in 20 slices of the resting angle
LOW, HIGH = np.array([-5.4, -4]), np.array([3.9, 4])       # part of the plane that the proof looks at: angle from rest e, loop state x
SCALE, SHIFT = np.array([.4, .4, 3]), np.array([0, 0, .45])         # brings the three inputs of the networks to a similar size


# ---------- two models of the same inverter ----------
@numba.njit(parallel=True)
def still_to_go(e, x, s, delay, h=.01):
    """Simple model: adds up the distance from rest until the inverter settles, infinite if it slips. s is the resting angle: sin(s) = 1 / grid strength."""
    out = np.full(len(e), np.inf)
    for n in numba.prange(len(e)):
        a, b, total, m = e[n], x[n], 0., np.sin(s[n])
        def rate(a, b): u = np.sin(s[n] + a); return b + A * (m - u), m - u + B * m * (1 + delay * u) * b
        for _ in range(5000):
            far = np.hypot(a, b); total += h * far
            if far < .03: out[n] = total; break
            if abs(a) > 5.6: break
            da, db = rate(a, b); da, db = rate(a + h / 2 * da, b + h / 2 * db); a += h * da; b += h * db
    return out


@numba.njit(parallel=True)
def locks_back(e, x, s, slower, h=5e-5):
    """Detailed model: filter, current control, voltage filter, phase-locked loop and grid line. True if the inverter settles without slipping."""
    ok, xf = np.zeros(len(e), np.bool_), .15                                               # xf: reactance of the filter
    for n in numba.prange(len(e)):
        X = np.sin(s[n]); Z = (.1 + 1j) * X; tc, tf = .002 * slower[n], .001 * slower[n]   # grid line, and the delays of current control and voltage filter in s
        def rate(d, z, i, q, v):                                                           # angle, loop state, current, current controller, filtered voltage
            back = np.exp(-1j * d); u = (v + xf / (W0 * tc) * (1 - i * back) + q + 1j * xf * i * back) / back
            di = W0 / (xf + X) * (u - 1 - (.005 + 1j * xf + Z) * i); volt = (1 + Z * i + X / W0 * di) * back
            return KP * volt.imag + z, KI * volt.imag, di, .005 / tc * (1 - i * back), (volt - v) / tf
        d, z, i = s[n] + e[n], x[n] * WN, np.exp(1j * (s[n] + e[n])); q, v = .005 + 0j, 1 / i + Z
        for _ in range(80000):                                                             # up to 4 s, because slow control swings for long
            a = rate(d, z, i, q, v); a = rate(d + h / 2 * a[0], z + h / 2 * a[1], i + h / 2 * a[2], q + h / 2 * a[3], v + h / 2 * a[4])
            d += h * a[0]; z += h * a[1]; i += h * a[2]; q += h * a[3]; v += h * a[4]
            if abs(d - s[n]) > 5.6: break
            if abs(d - s[n]) < .02 and abs(z) < .02 * WN and abs(i * np.exp(-1j * d) - 1) < .02: ok[n] = True; break
    return ok


def runs(n, rng, strength, wrong, slower):
    """Random states after a fault: any angle between the two slipping points, loop up to 20 Hz off. Returns what the operator believes and whether the state is safe."""
    s = np.arcsin(1 / rng.uniform(*strength, n)); e, x = rng.uniform(-np.pi - 2 * s, np.pi - 2 * s), rng.uniform(-1.93, 1.93, n)
    believed = np.arcsin(np.sin(s) / rng.uniform(*wrong, n)); return (e + s - believed, x, believed), locks_back(e, x, s, rng.uniform(*slower, n))


def see(e, x, s): return (np.stack([e, x, s], 1) - SHIFT) * SCALE                          # what both networks get as input


# ---------- guarantee 1: statistics ----------
def statistics(rng, learn, promise, n=40000):
    """A network learns safe and unsafe from runs of the detailed model. A second set of runs sets its limit: the score that only 1% of the unsafe cases exceed."""
    state, safe = runs(n, rng, *learn); net = MLPClassifier(hidden_layer_sizes=(64, 64), activation="tanh", alpha=1e-5, max_iter=60, random_state=0).fit(see(*state), safe)
    state, safe = runs(n, rng, *promise); unsafe = np.sort(net.predict_proba(see(*state))[~safe, 1]); limit = unsafe[-int(PROMISE * (len(unsafe) + 1))]
    return lambda *state: net.predict_proba(see(*state))[:, 1] > limit


# ---------- guarantee 2: proof ----------
class Box:
    """A quantity on many small boxes: value c in the middle, slope g along the three sides, and nowhere more than r away from that straight line."""
    def __init__(s, c, g, r): s.c, s.g, s.r = c, g, r
    def reach(s): return np.abs(s.g).sum(0) + s.r
    def __add__(s, o): return Box(s.c + o.c, s.g + o.g, s.r + o.r) if isinstance(o, Box) else Box(s.c + o, s.g, s.r)
    def __mul__(s, o):
        if not isinstance(o, Box): return Box(s.c * o, s.g * o, s.r * abs(o))
        return Box(s.c * o.c, s.c * o.g + o.c * s.g, abs(s.c) * o.r + abs(o.c) * s.r + s.reach() * o.reach())
    def __matmul__(s, M): return Box(s.c @ M, s.g @ M, s.r @ abs(M))
    def bend(s, f, df, most): return Box(f(s.c), df(s.c) * s.g, abs(df(s.c)) * s.r + most / 2 * s.reach() ** 2)        # f of the quantity, where f curves at most by `most`


def sides(C, R): return [Box(C[:, [j]], np.eye(3)[j][:, None, None] * R[:, [j]], 0 * C[:, [j]]) for j in range(3)]     # e, x and s on boxes with middle C and half width R


def network(net, C, R):
    """The network on each box, and its slopes along e and x."""
    v = Box((C - SHIFT) * SCALE, np.stack([R * SCALE * k for k in np.eye(3)]), 0 * C)
    slopes = [Box(SCALE * k + 0 * C, np.zeros((3, *C.shape)), 0 * C) for k in np.eye(3)[:2]]
    for M, b in zip(net.coefs_, net.intercepts_):
        v = v @ M + b; slopes = [g @ M for g in slopes]
        if M is not net.coefs_[-1]: v = v.bend(np.tanh, lambda u: 1 - np.tanh(u) ** 2, .77); slopes = [g * (v * v * -1 + 1) for g in slopes]
    return v, *slopes


def bowl(P, C, R):
    """The quadratic function used close to rest, and its slopes along e and x."""
    e, x, _ = sides(C, R); return e * e * P[0, 0] + e * x * (2 * P[0, 1]) + x * x * P[1, 1], (e * P[0, 0] + x * P[0, 1]) * 2, (e * P[0, 1] + x * P[1, 1]) * 2


def proven_level(function, low, high, core, delay, slack=.02):
    """The level below which the function falls along every simple model with a delay term from 0 to `delay`, outside the core circle. Cuts boxes in two until all are settled."""
    low, high, n = np.array(low), np.array(high), np.array([24, 24, 1]); half = (high - low) / 2 / n; level, count = np.inf, 0
    C = np.stack(np.meshgrid(*[np.linspace(a + r, b - r, k) for a, b, r, k in zip(low, high, half, n)]), -1).reshape(-1, 3); R = np.tile(half, (len(C), 1))

    def look(c, r):
        v, along_e, along_x = function(c, r); e, x, s = sides(c, r); m, u = s.bend(np.sin, np.cos, 1), (s + e).bend(np.sin, np.cos, 1); pull = m + u * -1
        first = along_e * (x + pull * A) + along_x * (pull + m * x * B)                    # change of the function per unit of time without delay term,
        last = first + along_x * m * x * u * (B * delay)                                   # and with the largest one. All others lie between these two
        falls = lambda size: np.maximum(first.c + size * first.reach(), last.c + size * last.reach())[:, 0] < 0
        rim = (abs(c - (low + high) / 2) + r > (high - low) / 2 - 1e-9)[:, :2].any(1)
        fails = rim | (np.hypot(*c[:, :2].T) >= core) & ~falls(0)                          # it does not fall in the middle of the box
        unsure = rim | (np.hypot(*(abs(c) + r)[:, :2].T) >= core) & ~falls(1)              # not proven to fall in the whole box
        return v.c[:, 0], (v.c - v.reach())[:, 0], fails, unsure
    while len(C):
        k = len(C) // 5000 + 1; count += len(C); middle, least, fails, unsure = (np.concatenate(a) for a in zip(*map(look, np.array_split(C, k), np.array_split(R, k))))
        level = min(level, middle[fails].min(initial=np.inf)); keep = unsure & (least < level - slack)                         # a box above the level no longer matters
        C, R = C[keep], R[keep]; cut = np.eye(3)[(R * SCALE).argmax(1)] * R / 2; C, R = np.concatenate([C - cut, C + cut]), np.tile(R - cut, (2, 1))
    return level - slack, count


def proof(delay, seed, n=600000):
    """Trains a network on what is still to go, then finds the proven level in every slice. Close to rest the bowl takes over."""
    rng = np.random.default_rng(seed); s = rng.uniform(SLICES[0], SLICES[-1], n)
    e, x = (rng.uniform(LOW, HIGH, (n, 2)) * np.where(rng.uniform(size=n) < .3, rng.uniform(size=n), 1)[:, None]).T        # 30% of the states are pulled towards rest
    net = MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", alpha=1e-7, batch_size=500, max_iter=14, tol=0, n_iter_no_change=99, random_state=seed, warm_start=True)
    for rate in (3e-3, 1e-3, 3e-4): net.set_params(learning_rate_init=rate).fit(see(e, x, s), np.log1p(np.minimum(still_to_go(e, x, s, delay), 9)))
    levels, boxes = [], 0
    for a, b in zip(SLICES, SLICES[1:]):
        J = [np.array([[-A * c, 1], [-c, k]]) for c in np.cos([a, b]) for k in (B * np.sin(a), B * np.sin(b) * (1 + delay * np.sin(b)))]      # the model close to rest, extreme cases
        P = solve_continuous_lyapunov(J[-1].T, -np.diag([1, .5])); margin = min(np.linalg.eigvalsh(-(j.T @ P + P @ j))[0] for j in J)
        core = margin / (np.linalg.norm(P @ [A, 1]) + delay * B * np.sin(b) * np.linalg.norm(P[1]))                        # in this circle the bowl falls, by hand calculation
        top, k1 = proven_level(lambda C, R: bowl(P, C, R), [-1.6, -1.6, a], [1.6, 1.6, b], core, delay); core = (top / np.linalg.eigvalsh(P)[1]) ** .5
        level, k2 = proven_level(lambda C, R: network(net, C, R), [*LOW, a], [*HIGH, b], core, delay); levels.append(level); boxes += k1 + k2
    print(f"proof for a delay term up to {delay}: {boxes:,} boxes", flush=True)

    def approve(e, x, s):
        inside = (e > LOW[0]) & (e < HIGH[0]) & (abs(x) < HIGH[1]) & (s > SLICES[0]) & (s < SLICES[-1])
        return inside & (net.predict(see(e, x, s)) < np.array(levels)[np.clip(np.searchsorted(SLICES, s) - 1, 0, len(levels) - 1)])
    return approve


def equal_area(e, x, s):
    """The classical check, without learning: moving energy plus stored energy must stay below the stored energy at the slipping point."""
    m = np.sin(s); stored = lambda a: (1 - A * B * m) * (np.cos(s) - np.cos(s + a) - m * a); return (x + A * (m - np.sin(s + e))) ** 2 / 2 + stored(e) < stored(np.pi - 2 * s)


# ---------- test ----------
def main(seeds=(101, 102, 103), n=40000):
    rows, proofs, plane = [], [], {}

    def test(repeat, rng, checks):
        for name, conditions in TESTS.items():
            state, safe = runs(n, rng, *conditions)
            for check, approve in checks.items(): ok = approve(*state); rows.append((repeat, name, check, 100 * ok[~safe].mean(), 100 * ok[safe].mean(), ok[~safe].sum(), (~safe).sum()))
    for seed in seeds:                                                                     # each repeat learns, proves and tests with new random numbers
        rng = np.random.default_rng(seed); checks = {"equal area, no learning": equal_area, "statistics, as usual": statistics(rng, TODAY, TODAY),
            "statistics, prepared (mix)": statistics(rng, MIXED, MIXED), "statistics, prepared (corner)": statistics(rng, MIXED, CORNER),
            "proof, as usual": proof(0., seed), "proof, prepared": proof(DELAY, seed)}
        proofs.append(checks["proof, prepared"]); test(seed, rng, checks)
    checks["proof, prepared (any of three)"] = lambda *state: np.any([p(*state) for p in proofs], 0)                       # each proof holds on its own, so any of them may approve
    test("all", rng, {k: v for k, v in checks.items() if "any" in k})

    d = pd.DataFrame(rows, columns=["repeat", "test", "check", "missed", "accepted", "unsafe passed", "unsafe cases"]).round(3); d.to_csv("results.csv", index=False)
    for value, title in (("missed", "unsafe cases that pass, %"), ("accepted", "safe cases that are accepted, %")):
        print(f"\n{title}\n", d.groupby(["test", "check"], sort=False)[value].mean().unstack().round(2).to_string())
    for strength in (4, 2):                                                                # verdicts of the last repeat on a fine grid of states, for the figure
        angle, loop = (a.ravel() for a in np.meshgrid(np.linspace(-200, 180, 191), np.linspace(-20, 20, 121))); s = np.full(len(angle), np.arcsin(1 / strength))
        e, x = np.radians(angle) - s, loop * 2 * np.pi / WN; plane |= {f"{strength} {name}": check(e, x, s) for name, check in checks.items()} | {f"{strength} safe": locks_back(e, x, s, 0 * s + 1)}
    np.savez_compressed("plane.npz", angle=angle, loop=loop, **plane)


if __name__ == "__main__": main()
