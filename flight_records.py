"""Disturbance model identified from flight records (Section 5.7.1, Fig. 8(a), (b)).

Input: the onboard logs FLY139.csv and FLY140.csv of the WEMUAV data set (DJI Phantom 4 RTK, EPFL, 20 April 2021),
as distributed in sampleData/EPFL20210420/FLIGHT of https://github.com/meierkilian/WEMUAV (MIT licence).
Usage: python flight_records.py /path/to/WEMUAV/sampleData/EPFL20210420/FLIGHT
Writes simdata/flight.pkl (records of the disturbance acceleration, fits, densities and exponential moments).

Processing: the accelerometer measures the specific force; its body x and y components carry no thrust and are the
horizontal aerodynamic force per unit mass. Rotated to north-east axes, its centred 30 s moving average is the mean
drag, which the position loop compensates, and the remainder is the disturbance acceleration. Hover segments
(horizontal speed below 0.5 m/s, height above 3 m, motors on, at least 10 s), each centred, give the records.
"""
import os, sys, csv, pickle, time
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
G0 = 9.80665
DT = 0.1                     # log rate 10 Hz
COLS = ["Clock:offsetTime", "IMU_ATTI(0):accelX", "IMU_ATTI(0):accelY", "IMU_ATTI(0):accelZ",
        "IMU_ATTI(0):quatW:D", "IMU_ATTI(0):quatX:D", "IMU_ATTI(0):quatY:D", "IMU_ATTI(0):quatZ:D",
        "IMU_ATTI(0):velN", "IMU_ATTI(0):velE", "IMU_ATTI(0):relativeHeight:C", "Controller:motor_state:D"]
TAUS = (0.1, 0.2, 0.3, 0.4)
TAU_BAR = 0.4
L_DIR = 8                                     # covering directions, as in the controller
# arguments of the exponential moments (s/m): from the smallest argument 2 gamma / cos(pi/L) of Psi in the margins
# (gamma = 8) to beyond the minimisers of the quantile (2.4)
THETAS = np.geomspace(2 * 8.0 / np.cos(np.pi / L_DIR), 400.0, 30)


def load(fn):
    with open(fn) as f:
        hdr = next(csv.reader(f))
    A = np.genfromtxt(fn, delimiter=",", skip_header=1, usecols=[hdr.index(c) for c in COLS], invalid_raise=False)
    A = A[np.isfinite(A).all(1)]
    A = A[np.argsort(A[:, 0])]
    return dict(zip(["t", "ax", "ay", "az", "qw", "qx", "qy", "qz", "vn", "ve", "h", "motor"], A.T))


def horizontal_aero(d):
    """Body x/y specific force rotated to north-east axes [m/s^2]."""
    w, x, y, z = d["qw"], d["qx"], d["qy"], d["qz"]
    # rotation body -> NED, first two rows applied to (ax, ay, 0)
    r00 = 1 - 2 * (y * y + z * z); r01 = 2 * (x * y - w * z)
    r10 = 2 * (x * y + w * z); r11 = 1 - 2 * (x * x + z * z)
    fx, fy = d["ax"] * G0, d["ay"] * G0
    return np.stack([r00 * fx + r01 * fy, r10 * fx + r11 * fy], -1)


def moving_average(x, n):
    k = np.ones(n) / n
    pad = n // 2
    xp = np.pad(x, ((pad, n - 1 - pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(xp[:, j], k, mode="valid") for j in range(x.shape[1])], -1)


def records_of(d, vmax=0.5, hmin=3.0, min_len=10.0, win=30.0):
    f = horizontal_aero(d)
    dist = f - moving_average(f, int(round(win / DT)))
    good = (np.hypot(d["vn"], d["ve"]) < vmax) & (d["h"] > hmin) & (d["motor"] > 0.5)
    # regular 10 Hz grid only
    gap = np.r_[True, np.abs(np.diff(d["t"]) - DT) > 0.02]
    recs, start = [], None
    for k in range(len(good) + 1):
        inside = k < len(good) and good[k] and not (gap[k] and start is not None)
        if inside and start is None:
            start = k
        elif not inside and start is not None:
            if (k - start) * DT >= min_len:
                seg = dist[start:k]
                recs.append(seg - seg.mean(0))          # the position loop compensates the mean in each segment
            start = k if (k < len(good) and good[k]) else None
    return recs


def increments(recs, tau, stride=None):
    """Samples of M (sum of the disturbance acceleration over tau) and I (its time integral), both 2-D."""
    n = int(round(tau / DT)); stride = n if stride is None else stride
    wM = np.full(n, DT)
    wI = (tau - (np.arange(n) + 0.5) * DT) * DT
    Ms, Is = [], []
    for r in recs:
        for s in range(0, len(r) - n + 1, stride):
            seg = r[s:s + n]
            Ms.append(wM @ seg); Is.append(wI @ seg)
    return np.array(Ms), np.array(Is)


KMAX = 12


def loglik(X, tau, sig, lam, sJ):
    """Log-likelihood of 2-D increments of sigma W + compound Poisson with isotropic Gaussian marks."""
    k = np.arange(KMAX + 1)
    lp = -lam * tau + k * np.log(max(lam * tau, 1e-300)) - gammaln(k + 1)
    var = sig**2 * tau + k * sJ**2                       # (K,)
    r2 = np.sum(X**2, 1)[:, None]
    ll = lp[None] - np.log(2 * np.pi * var)[None] - r2 / (2 * var[None])
    return float(np.sum(logsumexp(ll, axis=1)))


def fit_jd(X, tau, x0=(0.06, 1.0, 0.06)):
    f = lambda z: -loglik(X, tau, *np.exp(z))
    best = None
    for s0 in (x0, (0.04, 0.3, 0.1), (0.08, 3.0, 0.04)):
        r = minimize(f, np.log(s0), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return np.exp(best.x), -best.fun


def fit_bm(X, tau):
    sig = np.sqrt(np.mean(np.sum(X**2, 1)) / (2 * tau))
    return sig, loglik(X, tau, sig, 0.0, 1.0)


def Psi_model(th, tau, sig, lam, sJ, ngrid=400):
    """Psi(theta; tau) = int_0^tau psi(theta q) dq with psi(x) = sig^2 x^2 / 2 + lam (exp(sJ^2 x^2 / 2) - 1)."""
    q = (np.arange(ngrid) + 0.5) / ngrid * tau
    x = np.multiply.outer(np.atleast_1d(th), q)
    return np.sum(0.5 * sig**2 * x**2 + lam * (np.exp(np.minimum(sJ**2 * x**2 / 2, 700)) - 1), -1) * tau / ngrid


def emp_moments(I, thetas, dirs):
    """max over covering directions of log E exp(theta n^T I)."""
    proj = I @ dirs.T                                    # (S, L)
    out = np.empty((len(thetas), dirs.shape[0]))
    for a, th in enumerate(thetas):
        out[a] = logsumexp(th * proj, axis=0) - np.log(len(I))
    return out.max(1)


def main(folder, out=os.path.join(HERE, "simdata", "flight.pkl"), B=400, seed=11):
    t0 = time.time()
    flights = {}
    for name in ("FLY139", "FLY140"):
        d = load(os.path.join(folder, name + ".csv"))
        flights[name] = dict(duration=float(d["t"][-1] - d["t"][0]), records=records_of(d))
        print(name, f"{flights[name]['duration']:.0f} s,", len(flights[name]["records"]), "records", flush=True)
    recs = [r for f in flights.values() for r in f["records"]]
    lens = np.array([len(r) * DT for r in recs])
    print(f"{len(recs)} records, {lens.sum():.0f} s in total, longest {lens.max():.0f} s", flush=True)
    allr = np.concatenate(recs)
    # correlation time of the disturbance acceleration (e-folding time of the mean autocorrelation)
    acs = []
    for r in recs:
        x = r - r.mean(0); n = len(x)
        ac = np.array([np.sum(x[:n - l] * x[l:]) for l in range(min(60, n // 2))]) / np.sum(x * x)
        acs.append(ac[:60] if len(ac) >= 60 else np.pad(ac, (0, 60 - len(ac)), constant_values=np.nan))
    acm = np.nanmean(acs, 0); zc = int(np.argmax(acm < np.exp(-1))) * DT    # e-folding time
    # fits over tau_bar
    M, I = increments(recs, TAU_BAR)
    (sig, lam, sJ), llj = fit_jd(M, TAU_BAR)
    sig_b, llb = fit_bm(M, TAU_BAR)
    aic_gain = (2 * 1 - 2 * llb) - (2 * 3 - 2 * llj)
    print(f"fit: sigma={sig:.4f} lambda={lam:.3f} sJ={sJ:.4f}  Brownian sigma={sig_b:.4f}  AIC gain {aic_gain:.0f}", flush=True)
    # block bootstrap over records
    rng = np.random.default_rng(seed)
    boot = []
    for b in range(B):
        pick = [recs[i] for i in rng.integers(0, len(recs), len(recs))]
        Mb, _ = increments(pick, TAU_BAR)
        boot.append(fit_jd(Mb, TAU_BAR, x0=(sig, lam, sJ))[0])
    boot = np.array(boot)
    ci = np.percentile(boot, [2.5, 97.5], 0)
    print("bootstrap 95% intervals", np.round(ci, 4).tolist(), flush=True)
    # density of |M| over tau_bar
    rM = np.linalg.norm(M, axis=1)
    edges = np.linspace(0, max(0.45, np.percentile(rM, 99.9)), 31)
    hist, _ = np.histogram(rM, edges, density=True)
    # exponential moments and calibration of a common inflation of sigma and sJ
    ang = np.pi * np.arange(L_DIR) / L_DIR * 2
    dirs = np.stack([np.cos(ang), np.sin(ang)], -1)
    mom = {}
    for tau in TAUS:
        _, It = increments(recs, tau, stride=1)
        emp = emp_moments(It, THETAS, dirs)
        bs = []
        for b in range(B):
            pick = [recs[i] for i in rng.integers(0, len(recs), len(recs))]
            _, Ib = increments(pick, tau, stride=1)
            bs.append(emp_moments(Ib, THETAS, dirs))
        bs = np.array(bs)
        mom[tau] = dict(emp=emp, hi=np.percentile(bs, 97.5, 0), lo=np.percentile(bs, 2.5, 0))
    def dominated(f, ref):
        return all(np.all(Psi_model(THETAS, tau, f * sig, lam, f * sJ) >= mom[tau][ref] - 1e-12) for tau in TAUS)
    def smallest(ref):
        lo_, hi_ = 0.5, 10.0
        for _ in range(50):
            mid = 0.5 * (lo_ + hi_)
            lo_, hi_ = (lo_, mid) if dominated(mid, ref) else (mid, hi_)
        return hi_
    f_hi, f_pt = smallest("hi"), smallest("emp")
    cal = dict(sig=f_hi * sig, lam=lam, sJ=f_hi * sJ)
    print(f"inflation {f_hi:.3f} (bootstrap limit), {f_pt:.3f} (point estimates); calibrated {cal}", flush=True)
    res = dict(flights={k: dict(duration=v["duration"], n_records=len(v["records"])) for k, v in flights.items()},
               records=recs, rec_len=lens, acf=acm, corr_time=zc, M=M, fit=dict(sig=sig, lam=lam, sJ=sJ, ll=llj),
               bm=dict(sig=sig_b, ll=llb), aic_gain=aic_gain, boot=boot, ci=ci, hist=(edges, hist),
               thetas=THETAS, moments=mom, infl_hi=f_hi, infl_pt=f_pt, cal=cal, n_incr=len(M))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pickle.dump(res, open(out, "wb"))
    print(f"wrote {out} in {time.time() - t0:.0f} s", flush=True)
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "wemuav"))
