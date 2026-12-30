"""Jade engine: translucent skin of varying depth over a white core, waxy-white patches, accent veins.

Roles (material codes): 1 skin (translucent jade), 2 clear (uncoloured), 3 core (white), 4 accent (dark green).
Every interior voxel takes the look of its nearest surface point, so the layering follows any shape.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..noise import PermNoise
from ..parts import mesh_of
from ..voxel import ball_opening, grow as dilate, points, slabs

ROLES = ["skin", "clear", "core", "accent"]
NEEDS_NEAREST = True

# name: (default, min, max, unit, help).  Lists and choices have min/max None.
PARAMS = {
    "nat_share":   (0.55, 0.0, 0.9, "", "Share of the surface that is waxy white (clear over core)"),
    "nat_skin":    (0.8, 0.3, 2.0, "mm", "Clear layer over the core in waxy-white patches"),
    "min_w":       (1.5, 0.5, 4.0, "mm", "Narrowest waxy-white patch"),
    "min_patch":   (2.5, 1.0, 6.0, "mm", "Waxy patches smaller than about this across are dropped"),
    "feather":     (4.0, 0.0, 8.0, "mm", "Jade thins toward white patches over this distance"),
    "dither":      (1.5, 0.0, 3.0, "mm", "Band of white/jade specks at patch edges (0 = hard edge)"),
    "flat_deg":    (30.0, 0.0, 60.0, "deg", "Upward faces within this of horizontal keep at least 0.8 mm of jade"),
    "depth_u":     ([0, .30, .55, .80, .92, 1], None, None, "", "Jade depth curve: pattern rank points"),
    "depth_mm":    ([0.4, 0.6, 0.9, 1.4, 2.2, 3.2], None, None, "mm", "Jade depth curve: depth at each rank point"),
    "size_mm":     (0.0, 0.0, 40.0, "mm", "Cloud size (0 = size_frac of the model)"),
    "size_frac":   (0.21, 0.05, 0.5, "", "Cloud size as a share of the largest dimension"),
    "grad":        (0.35, 0.0, 1.0, "", "Whiter low, greener high"),
    "veinw":       (0.55, 0.0, 1.5, "", "Weight of soft veining in the cloud pattern"),
    "core_min":    (0.0, 0.0, 99.0, "mm", "Core never shallower than this (gap filled by core_role 'clear')"),
    "core_role":   ("core", None, None, "", "Material of the deep core: 'core' (white) or 'clear'"),
    "bed_skin":    (True, None, None, "", "Layer the bottom face like every other face"),
    # accent veins
    "vmode":       ("ridge", None, None, "", "Accent style: ridge, spots, all, sheet, marble"),
    "vshare":      (0.09, 0.0, 0.9, "", "Share of the surface with accent (ridge/spots)"),
    "vskin":       (0.4, 0.2, 2.0, "mm", "Jade skin over the accent"),
    "vskin_max":   (None, 0.2, 2.0, "mm", "If set, skin over veins wanders up to this (ghosting)"),
    "vmin":        (0.4, 0.2, 1.5, "mm", "Thinnest accent layer"),
    "vmax":        (0.8, 0.2, 2.0, "mm", "Thickest accent layer"),
    "vminarea":    (12.0, 0.5, 40.0, "mm2", "Accent pieces smaller than this are dropped"),
    "vnear":       (2.0, 0.0, 6.0, "mm", "Keep accent this far from white patches"),
    "vedge":       (0.4, 0.0, 1.0, "mm", "Extra skin toward vein edges, so veins feather"),
    "vwid":        (1.0, 0.2, 4.0, "mm", "sheet/marble: main vein width"),
    "vwid2":       (0.6, 0.0, 3.0, "mm", "sheet/marble: secondary vein width"),
    "vlambda":     (16.0, 4.0, 40.0, "mm", "marble: main vein spacing"),
    "vlambda2":    (9.0, 3.0, 30.0, "mm", "marble: secondary vein spacing"),
    "vturb":       (2.6, 0.0, 6.0, "rad", "marble: turbulence"),
    "vsec":        (0.35, 0.0, 1.0, "", "marble: share of the secondary network present"),
    "seed":        (7, 0, 9999, "", "Pattern seed"),
}


def _sizes(lab, n):
    """How many voxels each labelled piece has."""
    return np.bincount(lab[lab > 0], minlength=n + 1)[1:]


def _gradient(a, at):
    """np.gradient(a) at the voxels `at` (3 x n indices) only."""
    out = []
    for ax in range(3):
        lo, hi = list(at), list(at)
        lo[ax], hi[ax] = np.maximum(at[ax] - 1, 0), np.minimum(at[ax] + 1, a.shape[ax] - 1)
        out.append((a[tuple(hi)] - a[tuple(lo)]) / (hi[ax] - lo[ax]))
    return np.stack(out, 1)


def _blur(v, at, shape, sigma):
    """Values on the surface voxels `at` averaged with their neighbours (Gaussian, sigma in voxels). A wide blur is done
    on a grid a few times coarser, which looks the same and is many times faster."""
    f = max(1, int(sigma / 1.9))
    pos = (at + 0.5) / f - 0.5
    cell = np.floor(pos).astype(np.int64)
    fr = (pos - cell).astype(np.float32)
    big = tuple(int(np.ceil(n / f)) + 2 for n in shape)
    corners = []
    for c in range(8 if f > 1 else 1):                    # each value is shared among the coarse cells around it, and read
        o = [(c >> 2) & 1, (c >> 1) & 1, c & 1]           # back from them the same way
        w = np.ones(len(v), np.float32)
        for d in range(3 if f > 1 else 0):
            w = w * (fr[d] if o[d] else 1 - fr[d])
        corners.append((np.ravel_multi_index([cell[d] + 1 + o[d] for d in range(3)], big), w))
    n = int(np.prod(big))
    s = np.sqrt(max((sigma / f) ** 2 - (1 / 3 if f > 1 else 0), 0.01))      # the sharing blurs a little by itself
    out = []
    for x in (np.asarray(v, float), np.ones(len(v))):
        a = np.zeros(n)
        for i, w in corners:
            a += np.bincount(i, x * w, n)
        a = ndimage.gaussian_filter(a.reshape(big).astype(np.float32), s, mode="constant").ravel()
        out.append(sum(a[i] * w for i, w in corners))
    return out[0] / np.maximum(out[1], 1e-6)


SOFTEN = 0.15            # mm: how far a broken patch edge is evened out, to lose bits thinner than a printed line
SPECK = 0.8              # mm: patches of white or jade at a broken patch edge aren't left smaller than about this
RUN = 0.8                # mm: nor are pieces shorter than this within one level, which is how they get printed


def _short(m, at, size):
    """Which surface voxels of m are in pieces less than `size` voxels long at their own height. The tip of a big patch is
    no island, but where a layer cuts through it, it is printed as a dot of its own."""
    k = np.flatnonzero(m)
    if not len(k):
        return np.zeros(len(m), bool)
    x, y, z = at[:, k]
    lo = np.array([x.min(), y.min(), z.min()])
    v = np.zeros((x.max() - lo[0] + 1, y.max() - lo[1] + 1, z.max() - lo[2] + 1), bool)
    v[x - lo[0], y - lo[1], z - lo[2]] = True
    level = np.zeros((3, 3, 3), bool)
    level[:, :, 1] = True                    # joined to its neighbours at the same height only
    lab, n = ndimage.label(v, structure=level)
    lab = lab[x - lo[0], y - lo[1], z - lo[2]]
    long = np.zeros(n + 1, np.int32)
    for c in (x, y, x + y, x - y):           # its length along the grid and across it
        a, b = np.full(n + 1, 1 << 30), np.full(n + 1, -(1 << 30))
        np.minimum.at(a, lab, c)
        np.maximum.at(b, lab, c)
        long = np.maximum(long, b - a + 1)
    out = np.zeros(len(m), bool)
    out[k] = long[lab] < size
    return out


def _islands(m, shell, least):
    """Which surface voxels of m are in connected pieces of fewer than `least` voxels."""
    v = np.zeros(shell.shape, bool)
    v[shell] = m
    lab, n = ndimage.label(v, structure=np.ones((3, 3, 3)))
    if not n:
        return np.zeros(len(m), bool)
    small = np.r_[False, _sizes(lab, n) < least]
    return small[lab[shell]]


def generate(model, grid, p, log=print, look=None):
    """Material of every voxel. If `look` is a dict, the surface look (per surface voxel) is also put in it."""
    h, inside, t, idx = grid.h, grid.inside, grid.t, grid.idx
    lo, hi = grid.lo, grid.hi
    ext = hi - lo
    hmax = ext[2]
    nz = PermNoise(int(p["seed"]))
    vnoise, fbm = nz, nz.fbm

    shell = dilate(inside) & ~inside
    SP = points(grid, shell)
    at = np.stack(np.nonzero(shell))
    nrm = -_gradient(ndimage.gaussian_filter(inside.astype(np.float32), 1.5), at)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    log("surface voxels %d" % len(SP))
    kc = None                                 # painting: how strongly each surface voxel is painted, 0-1,
    if p.get("keep_clear"):                   # kept clear (kc), white (kw) and rich (kr); pa: painted at all
        from ..paint import fields
        kc, kw, kr = fields(SP, p["keep_clear"])
        pa = (kc + kw + kr) > 0
        if not pa.any():
            kc = None

    # ---- cloud pattern on the surface ----
    size = p["size_mm"] if p["size_mm"] else max(4.0, p["size_frac"] * ext.max())
    P = SP - (lo + hi) / 2 * np.array([1, 1, 0])
    q0 = P / size
    clouds = fbm(q0 + np.stack([fbm(q0 + 5.2), fbm(q0 + 1.3), fbm(q0 + 9.7)], 1) * 1.6, 5)
    q = P / np.array([size * .64, size * .64, size * 1.1])
    q = q + np.stack([fbm(q * .7 + 3.1, 3), fbm(q * .7 + 8.4, 3), fbm(q * .7 + 4.4, 3)], 1) * 0.9
    veins = np.clip((1 - np.abs(fbm(q, 3)) * 2.2 - 0.8) / 0.2, 0, 1)
    score = clouds + p["grad"] * (np.clip(P[:, 2], 0, None) / hmax - 0.5) + p["veinw"] * veins
    log("pattern evaluated, cloud size %.1f mm" % size)

    # ---- waxy-white patches ----
    smooth = _blur(score, at, inside.shape, 1.0 / h)
    smooth = smooth + 0.12 * (np.std(smooth) / 0.5) * fbm(P / 2.0 + 31.7, 3)
    # thin-part rule: white needs room for the clear skin plus a real core behind it
    reach = np.zeros(inside.size, np.float32)
    np.maximum.at(reach, idx[inside], np.minimum(t[inside], 4.5))
    reach = ndimage.maximum_filter(reach.reshape(inside.shape), size=int(round(1.0 / h)) | 1)[shell]
    can_nat = (reach >= p["nat_skin"] + 0.8) & (SP[:, 2] > lo[2])          # never on the bed face
    can_paint = can_nat                       # but white someone painted goes on thin parts too (a nose), see THIN_SKIN
    if kc is not None:
        can_paint = can_nat | ((kw > 0) & (SP[:, 2] > lo[2]))

    def patches(cut, grow=None):
        """The waxy-white patches on the surface; cut: how strongly they're painted away (keep clear and rich),
        grow: how strongly painted white, per surface voxel, or None."""
        if (p["nat_share"] > 0 or grow is not None) and can_nat.any():
            thr = np.quantile(smooth[can_nat], min(0.98, p["nat_share"] / max(can_nat.mean(), 1e-3)))
            nat = (smooth <= thr) & can_nat
            if cut is not None:                   # painted: white patches shrink toward their centres, gone at full
                nat &= smooth <= thr - cut * (thr - smooth.min() + 1e-6)
            if grow is not None:              # painted white: patches spread out from their centres, all white at full
                nat |= (smooth <= thr + grow * (smooth.max() - thr + 1e-6)) & can_paint
        else:
            nat = np.zeros(len(SP), bool)
        natv = np.zeros(inside.shape, bool)
        natv[shell] = nat
        r = max(1, int(round(p["min_w"] / 2 / h)))
        band = dilate(shell, r + 1)
        op = ball_opening(natv | (dilate(natv, r + 1) & band
                                  & ~dilate(~natv & shell, r + 1)), r)
        natv = op & shell
        del op, band
        lab, n = ndimage.label(natv, structure=np.ones((3, 3, 3)))
        if n:
            sz = _sizes(lab, n) * h * h
            natv = np.isin(lab, 1 + np.nonzero(sz >= 3 * p["min_patch"] ** 2)[0])
        holes = shell & ~natv
        lab, n = ndimage.label(holes, structure=np.ones((3, 3, 3)))
        if n:
            sz = _sizes(lab, n) * h * h
            natv |= np.isin(lab, 1 + np.nonzero(sz < 3 * p["min_w"] ** 2)[0])
        del lab, holes
        nat = natv[shell]
        # dithered patch edges
        D = p["dither"]
        if D > 0 and nat.any() and (~nat).any():
            din, _ = cKDTree(SP[~nat]).query(SP[nat], distance_upper_bound=D)
            dout, _ = cKDTree(SP[nat]).query(SP[~nat], distance_upper_bound=D)
            sd = np.empty(len(SP), np.float32)
            sd[nat] = np.minimum(din, D)
            sd[~nat] = -np.minimum(dout, D)
            bnd = np.abs(sd) < D
            pw = np.clip(0.5 + 0.5 * sd / D, 0, 1)
            fn = vnoise(P[bnd] / 0.7 + 71.3) + 0.5 * vnoise(P[bnd] / 0.35 + 13.9)
            u = np.empty(bnd.sum())
            u[np.argsort(fn)] = (np.arange(bnd.sum()) + 0.5) / max(bnd.sum(), 1)
            newn = nat.copy()
            newn[bnd] = u < pw[bnd]
            # Bits smaller than a printed line only add travel and stringing: even them out, then drop islands.
            # Short pieces go level by level, which can leave stripes a voxel high, so each round starts by evening out.
            for _ in range(2):
                newn[bnd] = _blur(newn.astype(np.float32), at, inside.shape, SOFTEN / h)[bnd] > 0.5
                for keep in (True, False):
                    newn[_short(newn == keep, at, RUN / h) & bnd] = not keep
                for keep in (True, False):
                    newn[_islands(newn == keep, shell, 2 * SPECK ** 2 / h ** 2) & bnd] = not keep
            newn &= (can_nat if grow is None else can_paint) | nat
            nat = newn
            natv[:] = False
            natv[shell] = nat
        if cut is not None:                       # filling and dithering never bring white back where fully painted
            nat &= cut < 1
        if grow is not None:
            nat |= (grow >= 1) & can_paint
        return nat

    log("thin-part rule: waxy white allowed on %.0f%% of the surface" % (100 * can_nat.mean()))
    nat0 = nat = patches(None)
    if kc is not None:                        # painted: worked out again, and used only where the brush reaches, so
        nat = np.where(pa, patches(kc + kr, kw), nat0)   # patch choices that depend on the whole surface stay as they were
    over = white_depth(p)                     # how deep the core starts under the white
    if kc is not None and (kw > 0).any():     # painted: where the part is thin, just deep enough to leave a core of 0.8 mm
        over = np.where(kw > 0, np.clip(reach - 0.8, min(THIN_SKIN, over), over), over) - 1e-6
    natv = np.zeros(inside.shape, bool)
    natv[shell] = nat
    log("waxy white on %.1f%% of the surface" % (100 * nat.mean()))

    # ---- jade depth ----
    dU, dM = p["depth_u"], p["depth_mm"]
    d = np.zeros(len(SP), np.float32)
    jm = ~nat
    if kc is None:
        o = np.argsort(score[jm])
        u = np.empty(o.size)
        u[o] = (np.arange(o.size) + 0.5) / max(o.size, 1)
    else:                                     # ranked among the unpainted jade, so depths elsewhere don't shift
        ref = np.sort(score[~nat0])
        u = (np.searchsorted(ref, score[jm]) + 0.5) / max(ref.size, 1)
    d[jm] = np.interp(u, dU, dM)
    if kc is not None:                        # kept clear: the jade evens out toward the look's typical depth;
        a, b = kc[jm], kr[jm]                 # rich: toward its deepest
        d[jm] = d[jm] * (1 - a - b) + np.interp(0.5, dU, dM) * a + max(dM) * b
    if nat.any() and p["feather"] > 0:
        dn, _ = cKDTree(SP[nat]).query(SP[jm], distance_upper_bound=p["feather"])
        if kc is not None and nat0.any():     # outside the painting, thin toward the white as unpainted
            out = ~pa[jm]
            dn[out] = cKDTree(SP[nat0]).query(SP[jm][out], distance_upper_bound=p["feather"])[0]
        dn = np.minimum(dn, p["feather"]) / p["feather"]
        d[jm] = np.minimum(d[jm], dM[0] + (dM[-1] - dM[0]) * dn)
    flat = nrm[:, 2] > np.cos(np.radians(p["flat_deg"]))
    d[flat & jm] = np.maximum(d[flat & jm], 0.8)

    # ---- accent veins ----
    vmode, VSKIN, VMIN, VMAX = p["vmode"], p["vskin"], p["vmin"], p["vmax"]
    VEDGE = p["vedge"]
    g = np.zeros(len(SP), np.float32)
    vprof = np.zeros(len(SP), np.float32)
    vsk_hi = VSKIN if p["vskin_max"] is None else p["vskin_max"]
    room = (reach >= vsk_hi + VEDGE * (vmode == "marble") + VMAX + 0.6) & (SP[:, 2] > lo[2])

    def accent_ok(nm):
        dn_ = cKDTree(SP[nm]).query(SP, distance_upper_bound=max(p["vnear"], 0.01))[0] if nm.any() else np.full(len(SP), np.inf)
        return ~nm & (dn_ > p["vnear"]) & room

    okv = okv_all = accent_ok(nat0)           # where accents could go without painting: shares are taken from it,
    if kc is not None:                        # so nothing changes outside the painting
        okv = np.where(pa, accent_ok(nat), okv_all) & (kc < 1)   # kept clear at full strength: no accent at all

    def keep_big(vm):
        vv = np.zeros(inside.shape, bool)
        vv[shell] = vm
        lab, n = ndimage.label(vv, structure=np.ones((3, 3, 3)))
        if n:
            sz = _sizes(lab, n) * h * h
            vm = vm & np.isin(lab, 1 + np.nonzero(sz >= p["vminarea"])[0])[shell]
        return vm

    if vmode == "marble" and okv.any():
        d1 = np.array([0.80, 0.42, 0.43]); d1 /= np.linalg.norm(d1)
        d2 = np.array([-0.35, 0.85, 0.40]); d2 /= np.linalg.norm(d2)

        def vband(dirv, lam, s):
            ph = (P @ dirv) / lam + p["vturb"] / (2 * np.pi) * nz.turb(P / (lam * 0.9), s)
            return np.abs(np.mod(ph, 1.0) - 0.5) * lam

        wmod = 0.35 + 0.65 * np.clip(0.5 + 1.6 * fbm(P / (p["vlambda"] * 0.5) + 61.0, 2), 0, 1)
        rel = vband(d1, p["vlambda"], 3.3) / (p["vwid"] * wmod)
        if p["vsec"] > 0:
            f = fbm(P / (p["vlambda"] * 0.6) + 91.0, 2)
            present = f > np.quantile(f, 1 - p["vsec"])
            rel = np.where(present, np.minimum(rel, vband(d2, p["vlambda2"], 17.1) / (p["vwid2"] * wmod)), rel)
        vm = keep_big(okv & (rel < 1))
        vprof[vm] = np.clip(1 - rel[vm], 0, 1)
        g[vm] = VMIN + (VMAX - VMIN) * vprof[vm] ** 0.8
    elif vmode == "sheet" and okv.any():
        def field(Q, s):
            qq = Q / np.array([size * 1.3, size * 1.3, size * 2.0])
            qq = qq + np.stack([fbm(qq * .7 + s + 2.7, 2), fbm(qq * .7 + s + 6.1, 2), fbm(qq * .7 + s + 9.3, 2)], 1) * 0.9
            return fbm(qq + s, 3)

        def dist_to_sheet(s):
            f0 = field(P, s)
            e = 0.1
            gr = np.stack([(field(P + np.array(v) * e, s) - f0) / e for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))], 1)
            return np.abs(f0) / np.maximum(np.linalg.norm(gr, axis=1), 1e-6)

        wmod = 0.45 + 0.55 * np.clip(0.5 + 1.5 * fbm(P / (size * 0.7) + 61.0, 2), 0, 1)
        rel = dist_to_sheet(0.0) / (p["vwid"] * wmod)
        if p["vwid2"] > 0:
            rel = np.minimum(rel, dist_to_sheet(37.0) / (p["vwid2"] * wmod))
        vm = keep_big(okv & (rel < 1))
        g[vm] = VMIN + (VMAX - VMIN) * np.clip(1 - rel[vm], 0, 1) ** 0.6
    elif vmode in ("ridge", "spots", "all") and okv.any() and (p["vshare"] > 0 or vmode == "all"):
        vq = P / np.array([size * 1.2, size * 1.2, size * 2.2])
        vq = vq + np.stack([fbm(vq * .8 + 2.7, 2), fbm(vq * .8 + 6.1, 2), fbm(vq * .8 + 9.3, 2)], 1) * 0.7
        ridge = (1 - np.abs(fbm(vq, 2)) * 4) if vmode == "ridge" else fbm(P / (size * 0.3) + 17.7, 3)
        rs = _blur(ridge, at, inside.shape, 0.8 / h)
        if vmode == "all":
            g[okv] = VMIN + (VMAX - VMIN) * np.clip(0.5 + rs[okv] * 2, 0, 1)
        else:
            thr = np.quantile(rs[okv_all], 1 - min(0.9, p["vshare"] / max(okv_all.mean(), 1e-3)))
            vm = keep_big(okv & (rs > thr))
            if vm.any():
                prof = np.clip((rs - thr) / max(1e-6, rs[vm].max() - thr), 0, 1)
                g[vm] = VMIN + (VMAX - VMIN) * prof[vm] ** 0.7
    if kc is not None:
        if kc.any():                          # kept clear: accent veins and spots thinner (paler), thin ones gone
            g = (g * (1 - np.clip(kc, 0, 1))).astype(np.float32)
            g[g < 0.1] = 0
        rich = (kr > 0) & ~nat & room         # rich: accent spreads under the whole area, thicker with the strength
        if rich.any():
            g[rich] = np.maximum(g[rich], (VMAX * kr[rich]).astype(np.float32))
            g[g < 0.1] = 0
            vprof[rich] = np.maximum(vprof[rich], kr[rich])
        vprof[g == 0] = 0
    log("accent on %.1f%% of the surface" % (100 * (g > 0).mean()))

    if p["vskin_max"] is None:
        sk = np.full(len(SP), VSKIN, np.float32)
    else:
        sk = (VSKIN + (p["vskin_max"] - VSKIN) * np.clip(0.5 + 1.5 * fbm(P / (size * 0.6) + 44.4, 2), 0, 1)).astype(np.float32)
    sk = sk + np.where(g > 0, VEDGE * (1 - vprof), 0).astype(np.float32)

    if look is not None:
        look.update(SP=SP, nat=natv[shell], d=d, g=g, sk=sk, over=over)

    # ---- every interior voxel takes the look of its nearest surface voxel ----
    def full(vals, dtype=np.float32):
        a = np.zeros(inside.shape, dtype)
        a[shell] = vals
        return a.ravel()

    d_, g_, sk_, nat_ = full(d), full(g), full(sk), natv.ravel()
    over_ = full(over) if np.ndim(over) else None
    mat = np.zeros(inside.shape, np.int8)

    def layer(x0, x1):
        w = np.flatnonzero(inside[x0:x1])
        i, tt = idx[x0:x1].ravel()[w], t[x0:x1].ravel()[w]
        mat[x0:x1].reshape(-1)[w] = assign(nat_[i], d_[i], g_[i], sk_[i], over if over_ is None else over_[i], tt, p)
    slabs(layer, len(mat))
    mat[shell & natv] = 2                     # carry the clear look just outside so the cut is exact
    return mat


THIN_SKIN = 0.3          # mm of clear over the core where white is painted on a part too thin for the usual layers


def white_depth(p):
    """How deep the core starts under waxy white, where the part is thick enough."""
    return max(p["nat_skin"], p["core_min"])


def assign(nat, dj, gv, skv, over, t, p):
    """The layering rule of generate() for single points: surface look (nat, dj, gv, skv, over) and depth t."""
    core = 3 if p["core_role"] == "core" else 2
    cm = np.maximum(t, 0) >= p["core_min"]
    m = np.where(t < dj, 1, np.where(cm, core, 2)).astype(np.int8)
    m = np.where(nat, np.where(t >= over, core, 2), m)
    vz = ~nat & (gv > 0)
    vm = np.where(t < skv, 1, np.where(t < skv + gv, 4, np.where(cm, core, 2)))
    return np.where(vz, vm, m).astype(np.int8)


def preview_sampler(model, grid, p, log=print):
    """For the preview: the surface look comes from the (coarse) grid, the layering is worked out at any depth.
    A point takes the look of the surface voxels nearest to it."""
    look = {}
    generate(model, grid, p, log=log, look=look)
    tree = cKDTree(look["SP"])

    def pattern(P):
        # Blended from the voxels around: with just the nearest one, a big model's coarse voxels show as blocks. Yes-or-no
        # things (clear look, accent or not) go by the majority, and an accent's depth by the accent voxels alone.
        r, i = tree.query(P, k=16, workers=-1)
        w = np.exp(-0.5 * ((r ** 2 - r[:, :1] ** 2) / (0.85 * grid.h) ** 2)).astype(np.float32)
        w /= w.sum(1, keepdims=True)
        g = look["g"][i]
        on = (w * (g > 0)).sum(1)
        depth = np.where(on > 0.5, (g * w * (g > 0)).sum(1) / np.maximum(on, 1e-6), 0)
        over = look["over"]
        if np.ndim(over):
            over = (over[i] * w).sum(1)
        return (look["nat"][i] * w).sum(1) > 0.5, (look["d"][i] * w).sum(1), depth, (look["sk"][i] * w).sum(1), over
    return pattern, (lambda pat, tn: assign(*pat, tn, p))


def build_parts(model, grid, mat, p, log=print):
    """Core first (shrunk one voxel so it can never reach the surface), then clear, accent; skin is the rest."""
    import manifold3d as mf
    inside = grid.inside
    core = (mesh_of(ndimage.binary_erosion(mat == 3, iterations=1), grid) ^ model) if (mat == 3).sum() > 2000 else mf.Manifold()
    clear_mask = (ndimage.binary_dilation(mat == 2, iterations=2) & ~(mat == 3) & ~(mat == 1) & ~(mat == 4)) | (mat == 2)
    clear = ((mesh_of(clear_mask, grid, min_vox=40, open_=False) ^ model) - core) if (mat == 2).sum() > 2000 else mf.Manifold()
    acc_mask = (mat == 4) | (ndimage.binary_dilation(mat == 4, iterations=2) & (mat == 3))
    accent = ((mesh_of(acc_mask, grid) ^ model) - core - clear) if (mat == 4).sum() > 300 else mf.Manifold()
    skin = model - core - clear - accent
    del inside
    return {1: skin, 2: clear, 3: core, 4: accent}
