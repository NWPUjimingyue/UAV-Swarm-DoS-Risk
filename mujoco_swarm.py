"""Rigid-body quadrotor swarms in the MuJoCo physics engine (Section 5.7.2, Fig. 9 and Table 4).

Each UAV is a 1.5 kg X-configuration quadrotor with six degrees of freedom, four rotors with first-order motor
lag (30 ms) and a thrust-to-weight ratio of 2.2, simulated by MuJoCo at 500 Hz. A geometric attitude controller and
an altitude loop track the acceleration set-point u_i that Algorithm 1 computes at 100 Hz from the received states.
The replayed flight-record gusts of Section 5.7.1 act on every vehicle as a horizontal force m_q a_g d(t).
A collision is a contact between two vehicles reported by the engine. B runs are separate worlds of one model.

Usage: python mujoco_swarm.py            (all studies; writes simdata/mujoco.pkl)
       python mujoco_swarm.py show       (only the two recorded runs of Fig. 9 and their renderings)
"""
import os, sys, time, pickle
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import swarmsim as ss

G = 9.81
MQ = 1.5                      # vehicle mass [kg]
ARM = 0.21                    # rotor axis distance from the centre [m]
ROTOR_R = 0.09                # rotor radius [m]; tip radius ARM + ROTOR_R = 0.30 m = d_min / 2
TWR = 2.2
FMAX = TWR * MQ * G / 4       # maximum thrust per rotor [N]
KM = 0.016                    # yaw moment per newton of thrust [m]
TAU_MOT = 0.03                # motor time constant [s]
PHYS_DT = 0.002               # engine step [s]
Z_REF = 2.0                   # flight height [m]
SPACING = 80.0                # distance between the worlds of a batch [m]


def quad_xml(tag, rgba):
    a = ARM / np.sqrt(2)
    rot = [(a, a, -1), (-a, a, 1), (-a, -a, -1), (a, -a, 1)]     # x, y, spin direction
    geoms = [f'<geom name="{tag}_core" type="box" size="0.08 0.08 0.03" mass="1.0" rgba="{rgba}"/>',
             f'<geom name="{tag}_cam" type="sphere" pos="0.07 0 -0.02" size="0.025" mass="0.02" rgba="0.15 0.15 0.15 1"/>']
    sites = []
    for k, (x, y, s) in enumerate(rot):
        geoms.append(f'<geom name="{tag}_arm{k}" type="capsule" fromto="0 0 0 {x:.4f} {y:.4f} 0" size="0.012" '
                     f'mass="0.05" rgba="0.2 0.2 0.2 1"/>')
        geoms.append(f'<geom name="{tag}_rot{k}" type="cylinder" pos="{x:.4f} {y:.4f} 0.02" size="{ROTOR_R} 0.004" '
                     f'mass="0.07" rgba="0.75 0.75 0.75 0.55"/>')
        sites.append(f'<site name="{tag}_s{k}" pos="{x:.4f} {y:.4f} 0.02" size="0.005"/>')
    return (f'<body name="{tag}" pos="0 0 {Z_REF}"><freejoint name="{tag}_j"/>' + "".join(geoms) + "".join(sites)
            + "</body>"), [(f"{tag}_s{k}", s) for k, (x, y, s) in enumerate(rot)]


def build_xml(B, N, colors):
    bodies, acts = [], []
    for b in range(B):
        for i in range(N):
            body, rs = quad_xml(f"w{b}q{i}", colors[i % len(colors)])
            bodies.append(body)
            for site, s in rs:
                acts.append(f'<general site="{site}" gear="0 0 1 0 0 {s * KM}" dyntype="filter" dynprm="{TAU_MOT}" '
                            f'ctrllimited="true" ctrlrange="0 {FMAX:.4f}"/>')
    return f"""<mujoco model="swarm">
  <option timestep="{PHYS_DT}" integrator="implicitfast"/>
  <visual><headlight ambient="0.38 0.38 0.38" diffuse="0.42 0.42 0.42" specular="0.05 0.05 0.05"/>
    <quality shadowsize="4096"/><global offwidth="2400" offheight="1800"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.90 0.90 0.88" rgb2="0.84 0.84 0.82" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0.0"/>
  </asset>
  <worldbody>
    <light pos="0 0 30" dir="0 0 -1" diffuse="0.45 0.45 0.45" castshadow="false"/>
    <geom name="floor" type="plane" size="{SPACING * B} 40 0.1" material="grid" contype="0" conaffinity="0"/>
    {''.join(bodies)}
  </worldbody>
  <actuator>{''.join(acts)}</actuator>
</mujoco>"""


# rendering colours of UAVs 1..8 (no green or cyan, so that the key also reads in greyscale by lightness)
COLORS = ["0.70 0.20 0.20 1", "0.16 0.36 0.62 1", "0.80 0.52 0.10 1", "0.36 0.62 0.86 1",
          "0.45 0.30 0.60 1", "0.80 0.44 0.60 1", "0.55 0.40 0.25 1", "0.40 0.40 0.40 1"]


class Plant:
    """Engine plant for swarmsim.simulate: plant(k, p, v, u) -> (p, v) on the arena plane."""

    def __init__(self, B, N, records, a_g, rng, dt_ctrl=0.01, log_every=5):
        self.B, self.N = B, N
        self.m = mujoco.MjModel.from_xml_string(build_xml(B, N, COLORS))
        self.d = mujoco.MjData(self.m)
        self.sub = int(round(dt_ctrl / PHYS_DT))
        self.bid = np.array([[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"w{b}q{i}") for i in range(N)]
                             for b in range(B)])
        self.qadr = self.m.jnt_qposadr[self.m.body_jntadr[self.bid]]
        self.vadr = self.m.jnt_dofadr[self.m.body_jntadr[self.bid]]
        self.off = np.zeros((B, N, 2)); self.off[..., 0] = (np.arange(B) * SPACING)[:, None]
        J = self.m.body_inertia[self.bid[0, 0]]
        self.J = J.copy()
        # allocation: [T, tx, ty, tz] = A f
        a = ARM / np.sqrt(2); pos = [(a, a, -1), (-a, a, 1), (-a, -a, -1), (a, -a, 1)]
        A = np.array([[1, 1, 1, 1], [y for x, y, s in pos], [-x for x, y, s in pos], [s * KM for x, y, s in pos]], float)
        self.Ainv = np.linalg.inv(A)
        # body of every geom -> (world, drone)
        gb = self.m.geom_bodyid
        lut = -np.ones((self.m.nbody, 2), int)
        for b in range(B):
            for i in range(N):
                lut[self.bid[b, i]] = (b, i)
        self.geom_wd = lut[gb]
        # replayed gusts: per vehicle a record, a start and a rotation
        self.dist = self._gusts(records, a_g, rng)
        self.k_ctrl = 0
        self.contact = np.zeros(B, bool); self.contact_t = np.full(B, np.nan)
        self.tilt_max = np.zeros(B); self.z_err = np.zeros(B)
        self.log_every = log_every; self.log = dict(t=[], q=[])

    def _gusts(self, records, a_g, rng, T_max=60.0):
        n = int(round(T_max / 0.1)) + 2
        out = np.zeros((self.B, self.N, n, 2))
        for b in range(self.B):
            for i in range(self.N):
                seq = []
                while sum(len(s) for s in seq) < n:
                    r = records[rng.integers(len(records))]
                    st = rng.integers(0, max(1, len(r) - 10)); seq.append(r[st:])
                x = np.concatenate(seq)[:n]
                th = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                out[b, i] = a_g * x @ R.T
        return out

    def _gust_at(self, t):
        x = t / 0.1; i0 = int(np.floor(x)); f = x - i0
        return self.dist[:, :, i0] * (1 - f) + self.dist[:, :, i0 + 1] * f

    def reset(self, p, v):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        for b in range(self.B):
            for i in range(self.N):
                qa, va = self.qadr[b, i], self.vadr[b, i]
                d.qpos[qa:qa + 3] = [p[b, i, 0] + self.off[b, i, 0], p[b, i, 1], Z_REF]
                d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
                d.qvel[va:va + 2] = v[b, i]
        d.act[:] = MQ * G / 4; d.ctrl[:] = MQ * G / 4
        mujoco.mj_forward(self.m, d)

    def _state(self):
        d = self.d
        qa, va = self.qadr, self.vadr
        pos = np.stack([d.qpos[qa + j] for j in range(3)], -1)
        quat = np.stack([d.qpos[qa + 3 + j] for j in range(4)], -1)
        vel = np.stack([d.qvel[va + j] for j in range(3)], -1)
        om = np.stack([d.qvel[va + 3 + j] for j in range(3)], -1)        # body-frame angular velocity
        R = d.xmat[self.bid].reshape(self.B, self.N, 3, 3)
        return pos, quat, vel, om, R

    def _lowlevel(self, u):
        pos, quat, vel, om, R = self._state()
        acc = np.concatenate([u, (4.0 * (Z_REF - pos[..., 2]) - 3.0 * vel[..., 2])[..., None]], -1)
        F = MQ * (acc + np.array([0, 0, G]))
        b3 = F / np.linalg.norm(F, axis=-1, keepdims=True)
        b1c = np.broadcast_to(np.array([1.0, 0, 0]), b3.shape)
        b2 = np.cross(b3, b1c); b2 /= np.linalg.norm(b2, axis=-1, keepdims=True)
        b1 = np.cross(b2, b3)
        Rd = np.stack([b1, b2, b3], -1)
        T = np.sum(F * R[..., :, 2], -1)
        E = np.einsum("bnji,bnjk->bnik", Rd, R) - np.einsum("bnji,bnjk->bnik", R, Rd)
        eR = 0.5 * np.stack([E[..., 2, 1], E[..., 0, 2], E[..., 1, 0]], -1)
        Jw = om * self.J
        tau = -np.array([4.0, 4.0, 1.5]) * eR - np.array([0.55, 0.55, 0.3]) * om + np.cross(om, Jw)
        f = np.einsum("ij,bnj->bni", self.Ainv, np.concatenate([T[..., None], tau], -1))
        self.d.ctrl[:] = np.clip(f, 0, FMAX).reshape(-1)
        tilt = np.degrees(np.arccos(np.clip(R[..., 2, 2], -1, 1)))
        self.tilt_max = np.maximum(self.tilt_max, tilt.max(1))
        self.z_err = np.maximum(self.z_err, np.abs(pos[..., 2] - Z_REF).max(1))

    def _contacts(self, t):
        d = self.d
        for c in d.contact[:d.ncon]:
            w1, i1 = self.geom_wd[c.geom1]; w2, i2 = self.geom_wd[c.geom2]
            if w1 >= 0 and w1 == w2 and i1 != i2 and not self.contact[w1]:
                self.contact[w1] = True; self.contact_t[w1] = t

    def __call__(self, k, p, v, u):
        if k == 0:
            self.reset(p, v)
        for s in range(self.sub):
            t = self.d.time
            self._lowlevel(u)
            gx = self._gust_at(t)
            xf = np.zeros((self.m.nbody, 6))
            xf[self.bid.reshape(-1), :2] = MQ * gx.reshape(-1, 2)
            self.d.xfrc_applied[:] = xf
            mujoco.mj_step(self.m, self.d)
            if self.d.ncon:
                self._contacts(self.d.time)
        pos, quat, vel, om, R = self._state()
        if k % self.log_every == 0:
            self.log["t"].append(self.d.time); self.log["q"].append(np.concatenate([pos, quat], -1).copy())
        return pos[..., :2] - self.off, vel[..., :2].copy()


def run_batch(ctrl, pr, B, N, T, seed, records, a_g, half=6.0, record=False):
    rng = np.random.default_rng(seed)
    plant = Plant(B, N, records, a_g, np.random.default_rng(seed + 1000))
    t0 = time.time()
    o = ss.simulate(ctrl, pr, B, N, T, rng, half=half, plant=plant, record=record)
    o.update(contact=plant.contact.copy(), contact_t=plant.contact_t.copy(), tilt_max=plant.tilt_max.copy(),
             z_err=plant.z_err.copy(), wall=time.time() - t0)
    if record:
        o["engine_log"] = dict(t=np.array(plant.log["t"]), q=np.array(plant.log["q"]))
    return o


def render(engine_log, path, t_snap, world=0, width=1600, height=1200, trail=True, cam=None, t_from=0.0, trail_w=0.018):
    """Offscreen MuJoCo rendering of one world of a recorded run at time t_snap, with the flown paths as trails."""
    q = engine_log["q"][:, world]                     # (T, N, 7) positions and quaternions
    ts = engine_log["t"]; N = q.shape[1]
    m = mujoco.MjModel.from_xml_string(build_xml(1, N, COLORS))
    d = mujoco.MjData(m)
    kk = int(np.argmin(np.abs(ts - t_snap)))
    for i in range(N):
        a = m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"w0q{i}")]]
        x = q[kk, i].copy(); x[0] -= world * SPACING
        d.qpos[a:a + 7] = x
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height, width, max_geom=20000)
    c = mujoco.MjvCamera()
    c.lookat[:] = (0.0, -0.6, 1.2); c.distance = 15.5; c.elevation = -52.0; c.azimuth = 90.0
    if cam:
        for k_, v_ in cam.items():
            setattr(c, k_, v_) if k_ != "lookat" else c.lookat.__setitem__(slice(None), v_)
    r.update_scene(d, camera=c)
    if trail:
        scn = r.scene
        for i in range(N):
            rgba = np.array([float(z) for z in COLORS[i % len(COLORS)].split()]); rgba[3] = 0.85
            k0 = int(np.argmin(np.abs(ts - t_from)))
            pts = q[k0:kk + 1, i, :3].copy(); pts[:, 0] -= world * SPACING
            for j in range(0, len(pts) - 1):
                if scn.ngeom >= scn.maxgeom - 1:
                    break
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, trail_w, pts[j], pts[j + 1])
                scn.ngeom += 1
    img = r.render()
    r.close()
    import matplotlib.image as mpimg
    mpimg.imsave(path, img)
    return img


def closest(engine_log, world=0):
    """Time and pair of the closest approach in a recorded run."""
    q = engine_log["q"][:, world, :, :2]
    d = np.linalg.norm(q[:, :, None] - q[:, None, :], axis=-1) + np.eye(q.shape[1]) * 1e9
    k = int(np.argmin(d.min((1, 2)))); i, j = np.unravel_index(np.argmin(d[k]), d[k].shape)
    return engine_log["t"][k], int(i), int(j), float(d[k, i, j])


def render_figure(res, folder=os.path.join(HERE, "figs")):
    """Panels of Fig. 9: (a) Proposed and (b) D-CBF over the whole run, (c) the first contact of D-CBF."""
    os.makedirs(folder, exist_ok=True)
    showP, showD = res["show"]["Proposed"], res["show"]["D-CBF"]
    P, D = showP["engine_log"], showD["engine_log"]
    T = min(P["t"][-1], D["t"][-1])
    wide = dict(lookat=(0.0, -0.3, 1.0), distance=14.5, elevation=-62.0, azimuth=90.0)
    render(P, os.path.join(folder, "engine_a.png"), T, cam=wide)
    render(D, os.path.join(folder, "engine_b.png"), T, cam=wide)
    tc = float(showD["contact_t"][0]) if showD["contact"][0] else closest(D)[0]
    k = int(np.argmin(np.abs(D["t"] - tc))); q = D["q"][k, 0]
    dd = np.linalg.norm(q[:, None, :2] - q[None, :, :2], axis=-1) + np.eye(q.shape[0]) * 1e9
    i, j = np.unravel_index(np.argmin(dd), dd.shape)
    mid = 0.5 * (q[i, :3] + q[j, :3])
    close = dict(lookat=tuple(mid), distance=3.2, elevation=-32.0, azimuth=125.0)
    render(D, os.path.join(folder, "engine_c.png"), tc, cam=close, t_from=max(0.0, tc - 3.0), trail_w=0.012)
    return dict(t_contact=tc, pair=(int(i), int(j)), d_pair=float(dd[i, j]))


def design_params(cal, a_g):
    """Controllers use the calibrated model of Section 5.7.1 with sigma and sigma_J scaled by a_g."""
    return ss.P(sig=a_g * cal["sig"], lam=cal["lam"], sJ=a_g * cal["sJ"])


def main(T=30.0, N=8, runs=25, batch=5, amps=(2.0, 4.0), ctrls=("D-CBF", "J-CBF", "Proposed"),
         out=os.path.join(HERE, "simdata", "mujoco.pkl")):
    fl = pickle.load(open(os.path.join(HERE, "simdata", "flight.pkl"), "rb"))
    recs, cal = fl["records"], fl["cal"]
    res = {}
    for a_g in amps:
        pr = design_params(cal, a_g)
        for ctrl in ctrls:
            parts = []
            for j in range(runs // batch):
                parts.append(run_batch(ctrl, pr, batch, N, T, seed=500 + 17 * j, records=recs, a_g=a_g))
            o = {k: np.concatenate([q[k] for q in parts]) for k in parts[0] if np.ndim(parts[0][k]) >= 1}
            o["wall"] = sum(q["wall"] for q in parts)
            res[(ctrl, a_g)] = o
            print(f"a_g={a_g} {ctrl:9s} contacts={int(o['contact'].sum()):2d}/{runs} failed={int(o['failed'].sum()):2d} "
                  f"minsep min {o['minsep'].min():.2f} med {np.median(o['minsep']):.2f}  wp {o['wp'].mean():.2f} "
                  f"cert {o['cert'].mean():.3f}  tilt {o['tilt_max'].max():.0f} deg  {o['wall']:.0f}s", flush=True)
            pickle.dump(res, open(out, "wb"))
    # one recorded run per method for the top views and the rendering (first world of seed 500)
    show = {}
    for ctrl in ("Proposed", "D-CBF"):
        show[ctrl] = run_batch(ctrl, design_params(cal, amps[-1]), 1, N, T, seed=500, records=recs, a_g=amps[-1],
                               record=True)
    res["show"] = show
    pickle.dump(res, open(out, "wb"))
    return res


def show_runs(T=30.0, N=8, a_g=4.0, out=os.path.join(HERE, "simdata", "engine_show.pkl")):
    """The two recorded runs of Fig. 9 (first world of seed 500, Proposed and D-CBF) and their renderings.

    Writes the engine logs to simdata/engine_show.pkl and the three renderings to figs/engine_*.png."""
    fl = pickle.load(open(os.path.join(HERE, "simdata", "flight.pkl"), "rb"))
    recs, cal = fl["records"], fl["cal"]
    show = {ctrl: run_batch(ctrl, design_params(cal, a_g), 1, N, T, seed=500, records=recs, a_g=a_g, record=True)
            for ctrl in ("Proposed", "D-CBF")}
    keep = {c: {k: o[k] for k in ("engine_log", "contact", "contact_t", "minsep", "failed", "collided")} for c, o in show.items()}
    pickle.dump(keep, open(out, "wb"))
    info = render_figure(dict(show=show))
    for c, o in show.items():
        print(f"recorded run {c}: contact {bool(o['contact'][0])} at {float(o['contact_t'][0]):.2f} s, "
              f"minimum separation {float(o['minsep'][0]):.2f} m, failed {bool(o['failed'][0])}")
    print("rendering (c):", info)
    return show, info


if __name__ == "__main__":
    if "show" in sys.argv[1:]:
        show_runs()                # only the two recorded runs and the renderings of Fig. 9 (about one minute)
    else:
        main()
