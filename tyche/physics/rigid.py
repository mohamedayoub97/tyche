"""Rigid-body flight and impact simulator for coins and dice.

Used (i) to generate *synthetic* training sequences that pre-train the temporal networks and
(ii) to test the estimators. It is never used to fabricate results for a real video.

Equations
---------
Torque-free rotation in the body frame (Euler's equations, Goldstein 2002 eq. 5.39; Landau 1976 §36):
    I1 dw1/dt = (I2 - I3) w2 w3,   I2 dw2/dt = (I3 - I1) w3 w1,   I3 dw3/dt = (I1 - I2) w1 w2
Orientation update with the exponential map of the rotation vector phi = w dt:
    q_{k+1} = q_k (x) [cos(|phi|/2), sin(|phi|/2) phi/|phi|]
Impulsive contact at a vertex with lever arm r and unit normal n (Goldstein 2002 §5; Strzalko 2010 ch. 2):
    K_n = 1/m + n . ((Iw^-1 (r x n)) x r),    J_n = -(1 + e) v_n / K_n
    Coulomb friction with sticking cap: J_t = min(mu J_n, |v_t| / K_t)
These are the ingredients of the dissipative bounce models of Nagler & Richter (2008),
Strzalko et al. (2008) and Kapitaniak et al. (2012).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import G


# ----------------------------------------------------------------------------- quaternions
def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def qrot(q: np.ndarray) -> np.ndarray:
    """Rotation matrix (body -> world) of a unit quaternion."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def qexp(phi: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(phi))
    if th < 1e-12:
        return np.array([1.0, *(0.5 * phi)])
    return np.array([np.cos(th / 2), *(np.sin(th / 2) * phi / th)])


def qnormalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q)


def random_quat(rng: np.random.Generator) -> np.ndarray:
    u = rng.random(3)
    return np.array([np.sqrt(1 - u[0]) * np.sin(2 * np.pi * u[1]), np.sqrt(1 - u[0]) * np.cos(2 * np.pi * u[1]),
                     np.sqrt(u[0]) * np.sin(2 * np.pi * u[2]), np.sqrt(u[0]) * np.cos(2 * np.pi * u[2])])


def slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        return qnormalize(q0 + a * (q1 - q0))
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


# ----------------------------------------------------------------------------- bodies
@dataclass
class Body:
    name: str
    verts: np.ndarray          # (N,3) body-frame vertices that may touch the table
    mass: float
    inertia: np.ndarray        # principal moments (I1, I2, I3)
    faces: np.ndarray          # (F,3) outward face normals in the body frame (outcome classes)
    restitution: float
    friction: float
    size: float                # characteristic diameter / edge (m)
    thickness: float = 0.0


def make_coin(diameter: float = 0.0243, thickness: float = 0.00175, mass: float = 0.00567) -> Body:
    r = diameter / 2
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
    verts = np.concatenate([np.c_[ring, np.full(24, thickness / 2)], np.c_[ring, np.full(24, -thickness / 2)]])
    i1 = mass * (r ** 2 / 4 + thickness ** 2 / 12)
    i3 = 0.5 * mass * r ** 2
    return Body("coin", verts, mass, np.array([i1, i1, i3]), np.array([[0, 0, 1.0], [0, 0, -1.0]]),
                restitution=0.45, friction=0.35, size=diameter, thickness=thickness)


# Face k+1 <-> index k. Opposite faces sum to 7: (1,6) (2,5) (3,4).
DIE_FACES = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float)


def make_die(edge: float = 0.016, mass: float = 0.005) -> Body:
    h = edge / 2
    verts = np.array([[sx * h, sy * h, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    i = mass * edge ** 2 / 6
    return Body("die", verts, mass, np.array([i, i, i]), DIE_FACES.copy(), restitution=0.4, friction=0.3, size=edge)


# ----------------------------------------------------------------------------- dynamics
def _wdot(w: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    i1, i2, i3 = inertia
    return np.array([(i2 - i3) / i1 * w[1] * w[2], (i3 - i1) / i2 * w[2] * w[0], (i1 - i2) / i3 * w[0] * w[1]])


def _rk4_w(w: np.ndarray, inertia: np.ndarray, dt: float) -> np.ndarray:
    k1 = _wdot(w, inertia)
    k2 = _wdot(w + 0.5 * dt * k1, inertia)
    k3 = _wdot(w + 0.5 * dt * k2, inertia)
    k4 = _wdot(w + dt * k3, inertia)
    return w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


V_REST = 0.12  # m/s, normal speeds below this are treated as inelastic to avoid Zeno behaviour


def _impulses(body: Body, p, v, q, wb):
    """Resolve vertex-plane (z=0) contacts. Returns updated (p, v, wb, touched)."""
    touched = False
    for _ in range(6):
        R = qrot(q)
        world = p + body.verts @ R.T
        k = int(np.argmin(world[:, 2]))
        if world[k, 2] >= 0:
            break
        p = p.copy(); p[2] -= world[k, 2]
        r = world[k] - p
        ww = R @ wb
        vc = v + np.cross(ww, r)
        n = np.array([0.0, 0.0, 1.0])
        vn = vc @ n
        if vn >= 0:
            continue
        iinv = R @ np.diag(1 / body.inertia) @ R.T
        kn = 1 / body.mass + n @ np.cross(iinv @ np.cross(r, n), r)
        e = body.restitution if vn < -V_REST else 0.0
        jn = -(1 + e) * vn / kn
        J = jn * n
        vt = vc - vn * n
        sp = np.linalg.norm(vt)
        if sp > 1e-9:
            t = vt / sp
            kt = 1 / body.mass + t @ np.cross(iinv @ np.cross(r, t), r)
            jt = min(body.friction * jn, sp / kt)
            J = J - jt * t
        v = v + J / body.mass
        ww = ww + iinv @ np.cross(r, J)
        wb = R.T @ ww
        touched = True
    return p, v, wb, touched


@dataclass
class Trajectory:
    t: np.ndarray
    pos: np.ndarray       # (T,3) world, z up (m)
    quat: np.ndarray      # (T,4) body -> world
    wb: np.ndarray        # (T,3) body angular velocity (rad/s)
    outcome: int          # face index, -1 if the body came to rest on an edge/vertex
    t_rest: float
    caught: bool
    bounces: int

    def at(self, t: float):
        i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
        a = float(np.clip((t - self.t[i]) / max(self.t[i + 1] - self.t[i], 1e-12), 0, 1))
        return (self.pos[i] * (1 - a) + self.pos[i + 1] * a, slerp(self.quat[i], self.quat[i + 1], a),
                self.wb[i] * (1 - a) + self.wb[i + 1] * a)


def top_face(body: Body, q: np.ndarray) -> tuple[int, float]:
    up = (qrot(q) @ body.faces.T).T[:, 2]
    k = int(np.argmax(up))
    return k, float(up[k])


def simulate(body: Body, p0, v0, q0, wb0, caught_z: float | None = None, t_max: float = 3.0,
             flat_cos: float = 0.97) -> Trajectory:
    """Integrate a toss. If `caught_z` is given the body is caught when it descends through that height."""
    p, v, q, wb = map(np.array, (p0, v0, q0, wb0))
    ts, ps, qs, ws = [0.0], [p.copy()], [q.copy()], [wb.copy()]
    t, still, bounces = 0.0, 0.0, 0
    in_contact = False
    caught = False
    while t < t_max:
        R = qrot(q)
        zmin = float((p + body.verts @ R.T)[:, 2].min())
        dt = 1e-3 if zmin > 0.02 else 2e-4
        in_contact = in_contact and zmin < 1e-4
        v = v + np.array([0, 0, -G]) * dt
        p = p + v * dt
        w_old = wb
        wb = _rk4_w(wb, body.inertia, dt)
        q = qnormalize(qmul(q, qexp(0.5 * (w_old + wb) * dt)))      # midpoint rule: second-order orientation update
        t += dt
        if caught_z is not None:
            if v[2] < 0 and p[2] <= caught_z:
                ts.append(t); ps.append(p.copy()); qs.append(q.copy()); ws.append(wb.copy()); caught = True
                break
        else:
            p, v, wb, touched = _impulses(body, p, v, q, wb)
            if touched:
                if not in_contact and v[2] > 0.05:
                    bounces += 1                  # count contact episodes that rebound, not solver steps
                in_contact = True
                wb = wb * np.exp(-12.0 * dt)      # rolling resistance on the felt, 12 s^-1
                v[:2] *= np.exp(-2.0 * dt)
                slow = float(np.linalg.norm(v)) < 0.05 and float(np.linalg.norm(wb)) < 4.0
                still = still + dt if slow else 0.0
                if still > 0.1:
                    ts.append(t); ps.append(p.copy()); qs.append(q.copy()); ws.append(wb.copy())
                    break
        if True:
            ts.append(t); ps.append(p.copy()); qs.append(q.copy()); ws.append(wb.copy())
    k, c = top_face(body, q)
    outcome = k if c >= flat_cos or caught else -1
    if caught:
        outcome = k
    return Trajectory(np.array(ts), np.array(ps), np.array(qs), np.array(ws), outcome, t, caught, bounces)


def random_toss(body: Body, rng: np.random.Generator, bounce: bool) -> dict:
    """Random human-like launch conditions (ranges follow the high-speed measurements in Diaconis et al. 2007:
    ~38 rev/s ~ 240 rad/s spin for coins, launch speeds of a few m/s, small precession)."""
    q0 = random_quat(rng)
    if body.name == "coin":
        z0 = rng.uniform(0.9, 1.3)
        vz = rng.uniform(2.2, 4.5)
        om = rng.uniform(100, 300)
        alpha = rng.uniform(0, 2 * np.pi)
        ww = om * np.array([np.cos(alpha), np.sin(alpha), 0.0])
        # start with the normal along +z or -z, with a wobble angle (precession, Diaconis 2007 sec. 4)
        side_up = rng.random() < 0.5
        wob = rng.uniform(0.0, 0.25)
        axis = np.array([-np.sin(alpha), np.cos(alpha), 0.0])
        ang = wob + (0.0 if side_up else np.pi)
        q0 = np.array([np.cos(ang / 2), *(np.sin(ang / 2) * axis)])
        wb0 = qrot(q0).T @ ww
        meta = dict(start_up=int(not side_up))
    else:
        z0 = rng.uniform(0.25, 0.5)
        vz = rng.uniform(0.5, 2.5)
        ww = rng.normal(size=3)
        ww = ww / np.linalg.norm(ww) * rng.uniform(15, 70)
        wb0 = qrot(q0).T @ ww
        meta = {}
    vh = rng.normal(scale=0.35 if bounce else 0.05, size=2)
    return dict(p0=np.array([0.0, 0.0, z0]), v0=np.array([vh[0], vh[1], vz]), q0=q0, wb0=wb0, meta=meta,
                caught_z=None if bounce else z0)
