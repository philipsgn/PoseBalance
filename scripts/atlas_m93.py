"""PoseBalance M9.3. Retarget atlas_pose to Blender Studio's unmodified neutral cage."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from atlas_pose import pose, unit, X, Y, Z

root = Path(".ruff_cache/studio")
raw = np.load(root / "raw.npz", allow_pickle=False)
rest = raw["v"][:, [0, 2, 1]] * [1, 1, -1]
faces = np.empty(len(raw["counts"]), object)
faces[:] = np.split(raw["indices"], np.cumsum(raw["counts"])[:-1])
ids = raw["ids"]
x, y, z = rest.T
a = abs(x)
edges = np.array(
    [(u, v) for f in faces for u, v in zip(f, list(f[-1:]) + list(f[:-1]))], int
).T
adj = coo_matrix((np.ones(len(edges[0])), edges), shape=(len(x),) * 2).tocsr()
degree = np.maximum(1, adj.sum(1).A)


def blur(v, n):
    for _ in range(n):
        v = 0.45 * v + 0.55 * (adj @ v) / degree
    return v


def region(*numbers):
    out = np.zeros(len(rest), bool)
    for f in faces[np.isin(ids, numbers)]:
        out[list(f)] = 1
    return out


arm = region(9, 10, 11, 12, 20, 21) | (a > 0.29)
leg = ~arm & (y < 0.84)


def ramp(k):
    return np.clip(k, 0, 1)


def rot(u, v):
    u, v = unit(u), unit(v)
    axis = np.cross(u, v)
    if np.linalg.norm(axis) < 1e-6:
        axis = np.cross(u, X if abs(u[0]) < 0.8 else Y)
    return Rotation.from_rotvec(
        unit(axis) * np.arccos(np.clip(u @ v, -1, 1))
    ).as_matrix()


def chain(s):
    return [
        np.array([s * xx, yy, zz])
        for xx, yy, zz in [
            (0.18, 1.347, 0.001),
            (0.29, 1.087, -0.012),
            (0.37, 0.885, 0.078),
            (0.405, 0.72, 0.12),
            (0.092, 0.841, 0.015),
            (0.144, 0.45, 0.022),
            (0.186, 0.068, -0.028),
            (0.224, 0.023, 0.11),
        ]
    ]


pelvis = np.array([0, 0.863, 0.012])
weights = [np.ones(len(x))]
for s in [-1, 1]:
    u = arm & (x * s > 0)
    lower_contact = leg & (x * s > 0)
    shoulder = u * ramp((a - 0.135) / 0.078)
    elbow = u * ramp((1.145 - y) / 0.105)
    wrist = u * ramp((0.919 - y) / 0.066)
    hip = lower_contact * ramp((0.875 - y) / 0.115)
    knee = lower_contact * ramp((0.517 - y) / 0.132)
    ankle = lower_contact * ramp((0.116 - y) / 0.085)
    weights.extend(
        [shoulder - elbow, elbow - wrist, wrist, hip - knee, knee - ankle, ankle]
    )
weights = np.maximum(np.stack(weights, 1), 0.0)
weights[:, 0] = ramp(1 - weights[:, 1:].sum(1))
weights = blur(weights, 5)
weights /= weights.sum(1, keepdims=True)


def ease(t):
    u = np.clip(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def excursion(t, start=0.025, apex=0.465, hold=0.55, end=0.995):
    return ease((t - start) / (apex - start)) * ease((end - t) / (end - hold))


def motion(m, t):
    # Targets are based on this cage's own segment lengths, in scene units.
    from atlas_pose import hinge

    t = t % 1
    alternating = m in (4, 5, 7, 8)
    clock = t * 2 % 1 if alternating else t
    active = 1 if t < 0.5 else -1
    v = excursion(clock)
    lead = excursion(clock, 0.005, 0.425, 0.56, 0.975)
    step = excursion(clock, 0.018, 0.30, 0.706, 0.987)
    sink = excursion(clock, 0.235, 0.492, 0.53, 0.799)
    B = np.eye(3)
    o = 0.863 * Y
    if m == 3:
        angle = 0.781 - 0.152 * v
        up = Y * np.sin(angle) + Z * np.cos(angle)
        B = np.stack([X, up, Z * np.sin(angle) - Y * np.cos(angle)], 1)
        o = 0.143 * Y - 0.645 * Z + 0.795 * up
    elif m == 4:
        shift = excursion(clock, 0.006, 0.225, 0.76, 0.996)
        o = 0.866 * Y - active * 0.09 * shift * X
    elif m == 5:
        B = Rotation.from_rotvec(X * (0.055 * step + 0.102 * sink)).as_matrix()
        o = Y * (0.86 - 0.08 * step - 0.26 * sink) + Z * (0.297 * step + 0.057 * sink)
    elif m == 6:
        B = Rotation.from_rotvec(0.676 * lead * X).as_matrix()
        o = Y * (0.856 - 0.34 * v) - Z * 0.237 * lead
    elif m in (7, 11):
        angle = 0.478 * v if m == 11 else 0.0
        B = Rotation.from_rotvec((-np.pi / 2 - angle) * X).as_matrix()
        o = (0.107 + 0.45 * np.sin(angle)) * Y + (0.45 * np.cos(angle) - 0.45) * Z
    elif m == 8:
        B = Rotation.from_rotvec(np.pi / 2 * X).as_matrix()
        o = 0.454 * Y + 0.015 * Z - active * 0.018 * lead * X
    elif m == 9:
        v = excursion(t, 0.02, 0.335, 0.66, 0.99)
        B = Rotation.from_rotvec((-np.pi / 2 + 0.693 - 0.339 * v) * Z).as_matrix()
        o = (0.168 + 0.115 * v) * Y + (0.009 - 0.032 * v) * X
    p = dict(pelvis=o, right=B @ X, front=B @ Z, chest=o + 0.46 * (B @ Y))
    p["reach"] = v
    for s, k in [(-1, "l"), (1, "r")]:
        sh, e, w, h, hip, kn, ank, toe = chain(s)
        u, f = np.linalg.norm(e - sh), np.linalg.norm(w - e)
        l, c = np.linalg.norm(kn - hip), np.linalg.norm(ank - kn)
        S = o + B @ (sh - pelvis)
        H = o + B @ (hip - pelvis)
        lat = s * X
        leg = v if s == active else 0.0
        armv = lead if s != active else 0.0
        A = 0.068 * Y + 0.112 * lat - 0.028 * Z
        T = A + toe - ank
        K = hinge(H, A, Z, l, c)
        d = unit(-Y + 0.195 * lat)
        E = S + u * d
        W = E + f * unit(d + 0.22 * Z)
        F = W + 0.16 * unit(W - E)
        if m in (1, 2, 10):
            a = 0.165 + 1.395 * v if m == 1 else 0.96 + (1.58 if m == 2 else 1.46) * v
            D = unit(
                lat * np.sin(a)
                - Y * np.cos(a)
                + Z * (0.062 + 0.055 * v if m != 10 else -0.16)
            )
            if m == 1:
                G = unit(D + 0.115 * Z + 0.042 * Y)
            else:
                G = unit(
                    Y + lat * (-0.19 + 0.665 * lead) + (0.08 if m == 2 else -0.027) * Z
                )
            E = S + u * D
            W = E + f * G
            F = W + 0.157 * unit(G - 0.05 * Z)
            if m == 10:
                A += 0.16 * Z
                T += 0.16 * Z
                K = hinge(H, A, Z, l, c)
        elif m == 3:
            A = 0.143 * Y - 0.645 * Z + 0.098 * lat
            K = H + 0.5 * (A - H) + 0.01 * (B @ Z)
            T = A + 0.076 * Z - 0.125 * Y
            W = 0.692 * Y + 0.614 * Z + 0.223 * lat
            E = hinge(S, W, lat + 0.14 * Y - 0.22 * Z, u, f)
            F = W + 0.16 * Z
        elif m == 4:
            side = excursion(clock, 0.156, 0.477, 0.55, 0.877)
            if s == active:
                a = 0.055 + 0.51 * side
                K = H + l * unit(-Y * np.cos(a) + lat * np.sin(a) + 0.047 * Z)
                A = K + c * unit(-Y * np.cos(a) + lat * np.sin(a) - 0.081 * Z)
                take = excursion(clock, 0.025, 0.215, 0.78, 0.976)
                A0 = 0.068 * Y + 0.126 * lat - 0.028 * Z
                K0 = hinge(H, A0, Z, l, c)
                K = (1 - take) * K0 + take * K
                A = (1 - take) * A0 + take * A
                T = A + toe - ank
            else:
                A = 0.068 * Y + 0.126 * lat - 0.028 * Z
                K = hinge(H, A, Z, l, c)
                T = A + toe - ank
            E = S + u * unit(-Y + lat * (0.24 + 0.425 * side) + 0.065 * Z)
            W = E + f * unit(-Y + lat * (0.146 + 0.37 * side) + 0.36 * Z)
            F = W + 0.16 * unit(W - E)
        elif m == 5:
            if s == active:
                A += 0.642 * step * Z + 0.065 * np.sin(np.pi * step) * Y
                T = A + toe - ank
            else:
                pivot = 0.91 * step + 0.27 * sink
                R = Rotation.from_rotvec(X * pivot).as_matrix()
                A += 0.15 * Z - 0.056 * Y - R @ (0.15 * Z - 0.056 * Y)
                T = A + R @ (toe - ank)
            K = hinge(H, A, Z + 0.053 * lat, l, c)
            swing = -s * active
            E = S + u * unit(-Y + lat * 0.36 + Z * (swing * 0.53 * step - 0.04))
            phase = 0.39 + (1.47 + 0.37 * swing) * excursion(
                clock, 0.025, 0.38, 0.612, 0.974
            )
            W = E + f * unit(-Y * np.cos(phase) + 0.04 * lat + Z * np.sin(phase))
            F = W + 0.157 * unit(W - E)
        elif m == 6:
            A += 0.064 * lat
            T = A + toe - ank
            K = hinge(H, A, Z + 0.13 * lat, l, c)
            a = 1.475 * lead + 0.088
            D = unit(Z * np.sin(a) - Y * np.cos(a) + lat * 0.17)
            E = S + u * D
            W = E + f * unit(D + Y * 0.155 - lat * 0.185)
            F = W + 0.16 * unit(W - E)
        elif m == 7:
            a = 1.31 * leg
            K = H + l * (np.cos(a) * Y + np.sin(a) * Z)
            A = K + c * unit(Z - 0.16 * leg * Y)
            T = A + 0.145 * Y + 0.054 * Z
            a = 1.387 * armv
            D = Y * np.cos(a) - Z * np.sin(a)
            E = S + u * unit(D + 0.055 * lat)
            W = E + f * unit(D + 0.094 * (np.sin(a) * Y + np.cos(a) * Z))
            F = W + 0.16 * unit(W - E)
        elif m == 8:
            a = 1.508 * leg
            K = H - l * (np.cos(a) * Y + np.sin(a) * Z)
            A = K - c * unit(Z - (0.241 - 0.209 * leg) * Y)
            T = A - 0.143 * Z - 0.024 * Y
            a = 1.536 * armv
            D = Z * np.sin(a) - Y * np.cos(a)
            E = S + u * unit(D + 0.053 * lat)
            W = E + f * unit(D + 0.092 * (Z * np.cos(a) + Y * np.sin(a)))
            F = W + 0.159 * Z
        elif m == 9:
            K = -0.383 * X + (0.066 if s == 1 else 0.188) * Y
            A = K - 0.126 * X - 0.348 * Z + 0.016 * Y
            T = A - 0.103 * Z - 0.091 * X
            if s == 1:
                E = 0.50 * X + 0.046 * Y
                W = E + 0.237 * Z - 0.017 * Y
                F = W + 0.157 * Z
            else:
                W = H + 0.089 * (B @ (-X)) + 0.101 * (B @ Y) + 0.05 * Z
                E = hinge(S, W, Y - 0.3 * Z, u, f)
                F = W - 0.131 * (B @ Y) + 0.05 * Z
        elif m == 11:
            A = 0.068 * Y + 0.122 * lat + 0.575 * Z
            T = A + toe - ank
            K = hinge(H, A, Y, l, c)
            E = S + u * unit(0.34 * lat + Z - 0.137 * Y)
            W = E + f * unit(0.18 * lat + Z - 0.042 * Y)
            F = W + 0.16 * Z
        for key, pt in zip(
            ("hip", "knee", "ankle", "toe", "shoulder", "elbow", "wrist", "hand"),
            (H, K, A, T, S, E, W, F),
        ):
            p[k + key] = pt
    return p


def rig(m, t):
    if m == 0:
        return rest.copy(), np.eye(3), np.zeros(3)
    live = 1 <= m <= 11
    p = motion(m, t) if live else pose(m if m != 12 else 0, t)
    B = np.stack((p["right"], unit(p["chest"] - p["pelvis"]), p["front"]), 1)
    origin = p["pelvis"] if live else p["pelvis"] * 0.922 - 0.032 * Y
    if m == 12:
        origin = 0.144 * Y
    if m == -1:
        origin = 0.877 * Y
    shift = origin - B @ pelvis
    transforms = [(B, shift)]
    for s, k in [(-1, "l"), (1, "r")]:
        sh, e, w, h, hip, kn, ank, toe = chain(s)

        def d(u, v):
            return unit(p[k + v] - p[k + u])

        ua, fa, ha = d("shoulder", "elbow"), d("elbow", "wrist"), d("wrist", "hand")
        th, ca, ft = d("hip", "knee"), d("knee", "ankle"), d("ankle", "toe")
        if m in (-1, 1, 2):
            th, ca, ft = kn - hip, ank - kn, toe - ank
        if m == -1:
            ua, fa, ha = -Y + s * 0.052 * X, -Y + 0.07 * Z, -Y + 0.1 * Z
        if m == 12:
            th = unit([s * 0.79, -0.07, 0.61])
            ca = unit([-s * 0.96, -0.14, 0.27 if s == 1 else 0.03])
            ft = unit([-s, 0.15, 0.05])
            ua = unit([s * 0.27, -1, 0.12])
            fa = unit([s * 0.22, -0.51, 0.72])
            ha = unit([s * 0.16, -0.48, 0.65])
        if m == 12:
            ha = unit([s * 0.23, -0.78, 0.42])
        for start, mid, end, tip, dirs, rootR in [
            (sh, e, w, h, [ua, fa, ha], B),
            (hip, kn, ank, toe, [th, ca, ft], B if live else np.eye(3)),
        ]:
            point = B @ (start - pelvis) + origin
            if start is hip and not live:
                point = origin + (0.092 * s) * p["right"] - 0.022 * Y
            R = rootR
            for j, (v0, v1, aim) in enumerate(
                zip([start, mid, end], [mid, end, tip], dirs)
            ):
                R = rot(R @ (v1 - v0), aim) @ R
                if j == 2 and start is hip and m in (5, 6, 11, 4, 10):
                    R = rot(toe - ank, aim)
                if j == 2 and start is sh and (m in (3, 8, 11) or (m == 9 and s == 1)):
                    # Rotate forearm about its long axis so the thumb lies on the inside.
                    def axes(length, normal):
                        u = unit(length)
                        w = unit(np.cross(u, normal))
                        return np.stack([u, np.cross(w, u), w], 1)

                    bind = axes([0.395 * s, -0.88, 0.133], [-0.893 * s, -0.438, -0.106])
                    R = axes(Z - Y * (0.065 if m in (8, 3) else 0.03), -Y) @ bind.T
                transforms.append((R, point - R @ v0))
                point = point + R @ (v1 - v0)
    # Hemisphere-aligned dual quaternion blending avoids elbow volume loss.
    Q = Rotation.from_matrix(np.stack([r for r, _ in transforms])).as_quat()
    for i in range(1, len(Q)):
        parent = 0 if i % 3 == 1 else i - 1
        if Q[parent] @ Q[i] < 0:
            Q[i] *= -1
    T = np.stack([t for _, t in transforms])
    D = 0.5 * np.column_stack(
        [T * Q[:, 3:] + np.cross(T, Q[:, :3]), -np.sum(T * Q[:, :3], 1)]
    )
    q = weights @ Q
    mag = np.linalg.norm(q, axis=1, keepdims=True)
    q /= mag
    dual = (weights @ D) / mag
    offset = 2 * (
        q[:, 3:] * dual[:, :3]
        - dual[:, 3:] * q[:, :3]
        + np.cross(q[:, :3], dual[:, :3])
    )
    out = Rotation.from_quat(q).apply(rest) + offset
    if live:
        # Medial thigh crease and arm pit: attenuate weight gradients only in flexion.
        joint = (
            ramp((0.093 - a) / 0.07) * ramp(1 - abs(y - 0.794) / 0.095)
            if m in (5, 6, 7, 8, 11)
            else np.zeros(len(x))
        )
        joint += ramp(1 - abs(y - 1.225) / 0.092) * ramp(1 - abs(a - 0.164) / 0.073)
        out += joint[:, None] * (blur(out, 4) - out)
    if m in (1, 2, 10):
        # Let the lateral clavicle follow elevation, leaving the neck still.
        follow = ease((a - 0.08) / 0.22) * ease((y - 1.08) / 0.20) + arm * ease(
            (1.28 - y) / 0.17
        )
        out[:, 1] += np.minimum(follow, 1.0) * p["reach"] * (0.009 if m == 1 else 0.022)
    if m == 11:
        # Shoulder girdle stays on the mat as the pelvis lifts.
        keep = ramp((y - 1.235) / 0.17) * (~arm)
        flat = Rotation.from_rotvec(-np.pi / 2 * X).as_matrix()
        neutral = (rest - pelvis) @ flat.T + 0.107 * Y
        out += keep[:, None] * (neutral - out)
        B, shift = flat, 0.107 * Y - flat @ pelvis
    if m in (7, 11):
        contact = ramp((y - 1.29) / 0.176) * (~arm)
        out -= 0.053 * contact[:, None] * Y
        shift -= 0.053 * Y
    if m in (3, 8, 9, 11):
        # Orient the whole chain between the two contact surfaces, no local scale.
        A = arm & (y < 0.92)
        L = leg & (y < 0.10)
        if m in (8, 9):
            L = leg & (y < 0.48)
        if m == 11:
            A = ~leg
        if m == 9:
            A = arm & (x > 0)
        active = (~leg) if m == 11 else A
        tip = 0 if m == 9 else 2
        for _ in range(4):
            lower_contact = out[L][out[L, 1].argmin()]
            u = out[active][out[active, 1].argmin()]
            den = u[tip] - lower_contact[tip]
            if abs(den) < 0.12:
                break
            correction = np.clip(
                ((0.66 if m == 3 else 0.0) - u[1] + lower_contact[1]) / den, -0.14, 0.14
            )
            turn = Rotation.from_rotvec(
                Z * correction if m == 9 else -X * correction
            ).as_matrix()
            out = out @ turn.T
            B = turn @ B
            shift = turn @ shift
    if m in (8, 9):
        # Sink the support knee to the mat locally with a smooth patellar falloff.
        for sign in (-1, 1):
            if m == 9 and sign < 0:
                continue
            mask = leg & (x * sign > 0) & (abs(y - 0.45) < 0.052)
            lift = out[mask, 1].min() - out[:, 1].min()
            out[:, 1] -= (
                lift
                * ease(1 - lift / 0.076)
                * ease(1 - abs(y - 0.45) / 0.19)
                * (leg & (x * sign > 0))
            )
    delta = -out[:, 1].min() if m != 12 else 0.0
    out[:, 1] += delta
    return out, B, shift + delta * Y


def heat(m):
    def ell(cx, cy, rx, ry):
        return ramp(1 - ((a - cx) / rx) ** 2 - ((y - cy) / ry) ** 2) ** 0.55

    cap = arm * ell(0.209, 1.327, 0.079, 0.094)
    bi = arm * ell(0.255, 1.223, 0.055, 0.106) * ramp((z + 0.02) / 0.06)
    core = (~arm) * ell(0.025, 1.084, 0.117, 0.148) * ramp((z - 0.03) / 0.055)
    quad = leg * ell(0.118, 0.648, 0.082, 0.18) * ramp((z + 0.01) / 0.07)
    glute = leg * ell(0.102, 0.815, 0.112, 0.12) * ramp((0.025 - z) / 0.075)
    chest = (~arm) * ell(0.094, 1.274, 0.091, 0.073) * ramp(z / 0.06)
    f = {
        1: cap + bi,
        2: cap + bi * 0.65,
        3: chest + cap * 0.65,
        4: glute + leg * ell(0.177, 0.731, 0.047, 0.132),
        5: quad + glute,
        6: quad + glute,
        7: core,
        8: glute + cap * 0.6,
        9: ell(0.119, 1.088, 0.06, 0.139) * (~arm),
        10: cap + chest * 0.4,
        11: glute + leg * ell(0.12, 0.641, 0.08, 0.164) * ramp(-z / 0.05),
    }.get(m, np.zeros(len(x)))
    return blur(ramp(f)[:, None], 1).ravel()


def peak(m):
    return 0.25 if m in [4, 5, 7, 8] else 0.5


tri = np.array(
    [(p[0], p[j], p[j + 1]) for p in faces for j in range(1, len(p) - 1)], np.int32
)
