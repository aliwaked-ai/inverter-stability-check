"""Checks behind the note.   Run: python check_models.py   (about ten minutes)

1. The detailed model against an independent solver that controls its own error, with the equations written in another frame.
2. With control ten times faster, the detailed model has to behave like the textbook model.
3. The simple model, simulated exactly, against the detailed model, for three sizes of the delay term.
4. The size of the delay term: the hand estimate against what the detailed runs show.
5. States approved by the prepared proof, on the simple model, while the delay term jumps at random between 0 and 2. None may slip.
"""
import numba, numpy as np
from scipy.integrate import solve_ivp
import weaker_grid as wg

rng, XF, GRIDS = np.random.default_rng(99), .15, {"strength 3 to 6": (3, 6), "strength 1.5 to 3": (1.5, 3)}
HAND = wg.W0 ** 2 * .002 * .001 / XF                                   # delay term by hand


def draw(n, strength): s = np.arcsin(1 / rng.uniform(*strength, n)); return rng.uniform(-np.pi - 2 * s, np.pi - 2 * s), rng.uniform(-1.93, 1.93, n), s


def solve(e, x, s, slower=1.):
    """One accurate run of the detailed model in the frame of the phase-locked loop. Returns the solution, the equations, and whether it ends at rest without slipping."""
    X = np.sin(s); Z, tc, tf = (.1 + 1j) * X, .002 * slower, .001 * slower
    def f(t, y, measured=False):                                       # angle, loop state, current, current controller, filtered voltage
        d, z, i, q, v = y; push = wg.W0 / (XF + X) * (v + XF / (wg.W0 * tc) * (1 - i) + q + 1j * XF * i - np.exp(-1j * d) - (.005 + 1j * XF + Z) * i)
        volt = np.exp(-1j * d) + Z * i + X / wg.W0 * push; speed = wg.KP * volt.imag + z
        return (volt.imag, speed) if measured else [speed, wg.KI * volt.imag, push - 1j * speed * i, .005 / tc * (1 - i), (volt - v) / tf]
    def slip(t, y): return abs(y[0].real - s) - 5.6
    slip.terminal = True; start = np.array([s + e, x * wg.WN, 1, .005, np.exp(-1j * (s + e)) + Z], complex)
    r = solve_ivp(f, (0, .8), start, method="BDF", rtol=1e-7, atol=1e-9, events=slip, dense_output=True)
    return r, f, r.t[-1] > .79 and abs(r.y[0, -1].real - s) < .02


e, x, s = draw(400, (1.5, 6)); own = wg.locks_back(e, x, s, np.ones(400)); textbook = np.isfinite(wg.still_to_go(e, x, s, 0.))
usual, quick = (np.array([solve(*c, k)[2] for c in zip(e, x, s)]) for k in (1., .1))
print(f"1. detailed model against scipy: same verdict in {(own == usual).sum()} of 400 cases", flush=True)
print(f"2. textbook model against the detailed one with control ten times faster: same verdict in {(textbook == quick).sum()} of 400 cases, with the usual control in {(textbook == usual).sum()}", flush=True)

print("3. simple model against the detailed one")
for name, strength in GRIDS.items():
    e, x, s = draw(40000, strength); safe = wg.locks_back(e, x, s, np.ones(40000))
    for q in (0., HAND, 2.): ok = np.isfinite(wg.still_to_go(e, x, s, q)); print(f"   {name}, delay term {q:.1f}: calls {100 * ok[~safe].mean():.1f}% of the unsafe states safe, and {100 * ok[safe].mean():.1f}% of the safe ones", flush=True)

print(f"4. delay term by hand: {HAND:.2f}")
for name, strength in GRIDS.items():
    found = []
    for c in zip(*draw(200, strength)):
        r, f, _ = solve(*c); m = np.sin(c[2])
        for t in np.arange(.01, r.t[-1], .001):                        # after the first 10 ms, wherever the loop moves fast enough to measure the term
            vq, speed = (a.real for a in f(t, r.sol(t), True)); u = np.sin(r.sol(t)[0].real)
            if abs(speed) > 20 and abs(u) > .5: found.append(((vq - m + u) / (m / wg.W0 * speed) - 1) / u)
    print(f"   {name}: median {np.median(found):.2f}, 80% of the values between {np.percentile(found, 10):.2f} and {np.percentile(found, 90):.2f}", flush=True)


@numba.njit(parallel=True)
def slips(e, x, s, most, h=.01):
    """Simple model with a new random delay term every ten steps. True if the inverter is not at rest at the end."""
    out = np.zeros(len(e), np.bool_)
    for n in numba.prange(len(e)):
        a, b, m, q = e[n], x[n], np.sin(s[n]), 0.
        def rate(a, b, q): u = np.sin(s[n] + a); return b + wg.A * (m - u), m - u + wg.B * m * (1 + q * u) * b
        for t in range(6000):
            if t % 10 == 0: q = most * (np.random.random() if n % 2 else np.random.randint(0, 2))          # any value, or only the two ends
            da, db = rate(a, b, q); da, db = rate(a + h / 2 * da, b + h / 2 * db, q); a += h * da; b += h * db
            if abs(a) > 5.6: break
        out[n] = np.hypot(a, b) > .05
    return out


check = wg.proof(wg.DELAY, 101); n = 300000; e, x = rng.uniform(wg.LOW, wg.HIGH, (n, 2)).T; s = rng.uniform(wg.SLICES[0], wg.SLICES[-1], n); ok = check(e, x, s)
print(f"5. jumping delay term: {slips(e[ok], x[ok], s[ok], wg.DELAY).sum()} of {ok.sum():,} approved states slip, and {slips(e[~ok], x[~ok], s[~ok], wg.DELAY).sum():,} of {(~ok).sum():,} refused ones")
