#!/usr/bin/env python3
"""Quasi-static linear elasticity of the GelMA body on the real (voxelised STL) cavity.

Method
  * 8-node trilinear hexahedra on a tensor-product voxel grid (uniform h, or graded: fine cells around the lumens).
  * Near-incompressible (undrained) gel: mean-dilatation / selective-reduced-integration
    element (shear term fully integrated, the lambda (volumetric) term from the element-mean
    divergence == Q1-P0 mixed u-p with the pressure eliminated). This does not volumetrically
    lock; nu is a parameter (0.45 / 0.49 / 0.499 compared) -- see `incompressibility check`
    (free-surface heave volume vs lumen volume gain).
  * BCs: gel bonded (u = 0) to every plastic voxel it touches; free top surface;
    lumen pressure as normal traction on the molded lumen walls (and the stub-end annuli).
  * Load cases: unit pressure "hat" functions along each lumen at KNOTS (fractions of the
    gel span).  Any lumen pressure profile p(s,t) is a combination of these, and the same
    solves give the distributed lumen compliance  dA(y)/dp_j  (incl. cross-talk).
  * Linear: displacement scales as 1/E exactly at fixed nu.

Limits: small strain, linear, no inertia (gel shear-wave transit over ~1 cm at ~1 m/s is
~10 ms << 600 ms period), no fluid drainage (undrained), perfect bonding, staircase lumen wall.
"""
from __future__ import annotations
import os, time
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy import ndimage as ndi
import gel_cavity_core as C
from gel_cavity_core import M, log, MMHG

KNOTS = np.array([0.0, 0.15, 0.38, 0.62, 0.85, 1.0])      # fraction of gel span from the U-bend end
E_REF = C.E_GEL

# ───────────────────────── grids ─────────────────────────
OX, OY = 0.0113, 0.0071           # small offsets so cell faces never coincide with STL vertices (as before)

def _axis(start, stop, direction, size_fn):
    """node coordinates walking from `start` towards `stop` with local cell size size_fn(cell centre estimate)."""
    n = [start]
    while (stop - n[-1]) * direction > 1e-9:
        h = size_fn(n[-1]); h = size_fn(n[-1] + direction * h / 2)
        n.append(n[-1] + direction * h)
    n = np.array(n)
    return n if direction > 0 else n[::-1]

def make_grid(spec):
    """spec: float h -> uniform grid (legacy, identical to the original code);  or dict(hf, hmax, g, wx, wy, wz) ->
    tensor-product graded grid: cell size hf inside the window box, growing as hf + g*distance (capped at hmax) outside.
    Returns node coordinate arrays (xn, yn, zn) in mm; the free surface z = M.ZTOP is always a node plane."""
    if not isinstance(spec, dict):
        h = float(spec)
        xg = np.arange(-19 + h / 2, 19, h) + OX; yg = np.arange(-19.5 + h / 2, 19.5, h) + OY
        zg = (M.ZTOP - h / 2 - h * np.arange(400))[::-1]; zg = zg[zg > M.FLOOR - 2 * h]
        node = lambda g: np.r_[g[0] - h / 2, g + h / 2]
        return node(xg), node(yg), node(zg)
    hf, hmax, g = spec["hf"], spec.get("hmax", 0.4), spec.get("g", 0.2)
    def sf(w):
        return lambda c: min(hmax, hf + g * max(0.0, w[0] - c, c - w[1]))
    xn = _axis(-19 + OX, 19 + OX, +1, sf(spec["wx"])); yn = _axis(-19.5 + OY, 19.5 + OY, +1, sf(spec["wy"]))
    zn = _axis(M.ZTOP, M.FLOOR - 0.6, -1, sf(spec["wz"]))
    return xn, yn, zn

WIN = (1.8, 0.4, 2.4)        # fine-window margins (mm): x beyond the lumen axes, y beyond the gel span, z about the lumen axis height
GROW = 0.3                    # cell-size growth outside the window: h = hf + GROW * distance
def parse_level(name):
    """'h0.3' uniform 0.3 mm;  'g0.1' graded, 0.1 mm cells around the lumens (default windows)."""
    v = float(name[1:])
    if name[0] == "h": return v
    L = M.LUM; xs = [L["art"]["x"], L["ven"]["x"]]
    return dict(hf=v, hmax=0.4, g=GROW, wx=(min(xs) - WIN[0], max(xs) + WIN[0]), wy=(-M.YT - WIN[1], M.YT + WIN[1]), wz=(L["art"]["z"] - WIN[2], L["art"]["z"] + WIN[2]))

def level_tag(name):
    return "h%03d" % round(float(name[1:]) * 100) if name[0] == "h" else "g%03d" % round(float(name[1:]) * 1000)

def domain(h):
    """h: float (uniform), level name, or (xn, yn, zn).  Voxel gel domain from the exact STL sections at the cell centres."""
    if isinstance(h, str): h = parse_level(h)
    xn, yn, zn = h if isinstance(h, tuple) else make_grid(h)
    xg, yg, zg = [(n[1:] + n[:-1]) / 2 for n in (xn, yn, zn)]
    SOL = np.zeros((len(xg), len(yg), len(zg)), bool)
    for k, zz in enumerate(zg): SOL[:, :, k], _ = C.slice_mask(2, zz, xg, yg)
    X, Y, Z = np.meshgrid(xg, yg, zg, indexing="ij")
    LMk = C._in_lumen(X, Y, Z)
    cand = ~SOL & (np.hypot(X, Y) < M.RIN + 0.3) & ~LMk
    lab, _ = ndi.label(cand); GEL = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    hf = float(np.min(np.diff(xn)))
    return dict(h=hf, xn=xn, yn=yn, zn=zn, xg=xg, yg=yg, zg=zg, SOL=SOL, GEL=GEL, DIR=LMk & ~SOL, X=X, Y=Y, Z=Z)

OFFS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
NODES = OFFS * 2 - 1

def element_matrices(hx, hy=None, hz=None):
    """K_G (per unit shear modulus) and K_L (per unit lambda), 24x24, brick hx*hy*hz (m). dof = 3*node + comp."""
    hy = hx if hy is None else hy; hz = hx if hz is None else hz; hh = (hx, hy, hz)
    gp = np.array([-1, 1]) / np.sqrt(3)
    KG = np.zeros((24, 24)); g = np.zeros(24); V = hx * hy * hz; w = V / 8
    Dm = np.diag([2, 2, 2, 1, 1, 1.0])
    for a in gp:
        for b in gp:
            for c in gp:
                xi = np.array([a, b, c]); dN = np.zeros((8, 3))
                for n in range(8):
                    for d in range(3):
                        o = [k for k in range(3) if k != d]
                        dN[n, d] = NODES[n, d] / 8 * (1 + NODES[n, o[0]] * xi[o[0]]) * (1 + NODES[n, o[1]] * xi[o[1]]) * (2 / hh[d])
                B = np.zeros((6, 24))
                for n in range(8):
                    B[0, 3 * n] = dN[n, 0]; B[1, 3 * n + 1] = dN[n, 1]; B[2, 3 * n + 2] = dN[n, 2]
                    B[3, 3 * n] = dN[n, 1]; B[3, 3 * n + 1] = dN[n, 0]
                    B[4, 3 * n + 1] = dN[n, 2]; B[4, 3 * n + 2] = dN[n, 1]
                    B[5, 3 * n] = dN[n, 2]; B[5, 3 * n + 2] = dN[n, 0]
                KG += w * B.T @ Dm @ B
                g += w * (B[0] + B[1] + B[2])
    return KG, np.outer(g, g) / V

STENCIL = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
def _sidx(d): return ((d[..., 0] + 1) * 3 + (d[..., 1] + 1)) * 3 + (d[..., 2] + 1)

class Elastic:
    """Near-incompressible gel on a (possibly graded) tensor-product hexahedral grid.  The matrix is assembled in 3x3-block
    (BSR) form on the free nodes only, in float64, directly in its final layout (no COO)."""
    def __init__(self, h, nu=0.499, E=E_REF, assemble=True):
        t0 = time.time(); d = domain(h); self.__dict__.update(d)
        self.nu = nu; self.E = E
        GEL = self.GEL; nx, ny, nz = GEL.shape; self.nshape = (nx + 1, ny + 1, nz + 1)
        self.dx, self.dy, self.dz = np.diff(self.xn), np.diff(self.yn), np.diff(self.zn)
        nid = np.arange(np.prod(self.nshape)).reshape(self.nshape)
        ei, ej, ek = np.where(GEL); self.eijk = (ei, ej, ek)
        self.nel = len(ei)
        fixed = np.zeros(self.nshape, bool); gn = np.zeros(self.nshape, bool)
        for o in OFFS:
            fixed[o[0]:o[0] + nx, o[1]:o[1] + ny, o[2]:o[2] + nz] |= self.SOL
            gn[o[0]:o[0] + nx, o[1]:o[1] + ny, o[2]:o[2] + nz] |= GEL
        self.free_n = gn & ~fixed; self.gel_n = gn
        self.nid = nid; self.nfree = int(self.free_n.sum())
        cid = np.full(self.nshape, -1, np.int64); cid[self.free_n] = np.arange(self.nfree); self.cid = cid
        self.ni = np.argwhere(self.free_n)                                                 # nfree,3 node (i,j,k)
        # loaded faces: gel cell a next to lumen cell b
        faces = []
        for ax in range(3):
            for sgn in (1, -1):
                sa = [slice(None)] * 3; sb = [slice(None)] * 3
                sa[ax] = slice(0, -1) if sgn == 1 else slice(1, None); sb[ax] = slice(1, None) if sgn == 1 else slice(0, -1)
                m = GEL[tuple(sa)] & self.DIR[tuple(sb)]
                ia = np.stack(np.where(m), 1); ia[:, ax] += (0 if sgn == 1 else 1)        # gel cell index
                on = OFFS[OFFS[:, ax] == (1 if sgn == 1 else 0)]                           # 4 nodes of cell a on that face
                fn = np.stack([nid[ia[:, 0] + o[0], ia[:, 1] + o[1], ia[:, 2] + o[2]] for o in on], 1)
                ib = ia.copy(); ib[:, ax] += sgn
                t = [k for k in range(3) if k != ax]; hs = (self.dx, self.dy, self.dz)
                area = hs[t[0]][ia[:, t[0]]] * hs[t[1]][ia[:, t[1]]] * 1e-6
                faces.append(dict(nodes=fn, ax=np.full(len(fn), ax), dirn=np.full(len(fn), -sgn), y=self.yg[ib[:, 1]], jy=ib[:, 1],
                                  art=self.xg[ib[:, 0]] < M.XC, area=area))
        self.F = {k: np.concatenate([f[k] for f in faces]) for k in faces[0]}
        log("elastic %s: %d elements, %d free nodes (%d dofs), %d loaded faces, grid %s (%.1fs)" % (str(h)[:40], self.nel, self.nfree, 3 * self.nfree, len(self.F["y"]), self.GEL.shape, time.time() - t0))
        if assemble: self.assemble(nu, E)

    def assemble(self, nu, E=E_REF):
        t0 = time.time(); self.nu = nu; self.E = E
        G = E / (2 * (1 + nu)); lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        ei, ej, ek = self.eijk; cid = self.cid; nf = self.nfree
        # block-CSR layout: row r, stencil s -> slot
        ni = self.ni; nb = np.zeros((nf, 27), np.int64)
        for s, d in enumerate(STENCIL):
            q = ni + d; ok = ((q >= 0) & (q < np.array(self.nshape))).all(1); c = np.full(nf, -1, np.int64)
            c[ok] = cid[q[ok, 0], q[ok, 1], q[ok, 2]]; nb[:, s] = c
        mask = nb >= 0; indptr = np.r_[0, np.cumsum(mask.sum(1))].astype(np.int32)
        slot = (np.cumsum(mask.ravel()) - 1).reshape(nf, 27); nnzb = int(mask.sum())
        indices = nb[mask].astype(np.int32); data = np.zeros((nnzb, 3, 3)); del nb
        # element classes by brick size
        key = (np.round(self.dx[ei] * 1e4).astype(np.int64) * 1000003 + np.round(self.dy[ej] * 1e4).astype(np.int64)) * 1000003 + np.round(self.dz[ek] * 1e4).astype(np.int64)
        uk, inv = np.unique(key, return_inverse=True)
        for c in range(len(uk)):
            sel = np.where(inv == c)[0]; e0 = sel[0]
            KG, KL = element_matrices(self.dx[ei[e0]] * 1e-3, self.dy[ej[e0]] * 1e-3, self.dz[ek[e0]] * 1e-3)
            K = (G * KG + lam * KL).reshape(8, 3, 8, 3).transpose(0, 2, 1, 3)               # a, b, 3, 3
            ii, jj, kk = ei[sel], ej[sel], ek[sel]
            nodes = [cid[ii + o[0], jj + o[1], kk + o[2]] for o in OFFS]
            for a in range(8):
                ra = nodes[a]
                for b in range(8):
                    cb = nodes[b]; ok = (ra >= 0) & (cb >= 0)
                    sl = slot[ra[ok], _sidx(OFFS[b] - OFFS[a])]
                    data[sl] += K[a, b]                                                      # rows unique within one (a,b)
        del slot, mask
        A = sp.bsr_matrix((data, indices, indptr), shape=(3 * nf, 3 * nf), blocksize=(3, 3)); A.sort_indices(); self.A = A
        log("  assembled BSR matrix: %d block rows, %.2f GB, %.1fs" % (nf, (A.data.nbytes + A.indices.nbytes) / 1e9, time.time() - t0))

    def rbm(self):
        """6 rigid-body modes on the free nodes (near-nullspace for smoothed aggregation)."""
        x = np.stack([self.xn[self.ni[:, 0]], self.yn[self.ni[:, 1]], self.zn[self.ni[:, 2]]], 1) * 1e-3
        B = np.zeros((self.nfree, 3, 6)); B[:, 0, 0] = B[:, 1, 1] = B[:, 2, 2] = 1
        B[:, 0, 4] = x[:, 2]; B[:, 0, 5] = -x[:, 1]; B[:, 1, 3] = -x[:, 2]; B[:, 1, 5] = x[:, 0]; B[:, 2, 3] = x[:, 1]; B[:, 2, 4] = -x[:, 0]
        B /= np.abs(x).max(); return B.reshape(3 * self.nfree, 6)

    def load_vector(self, p_face):
        """p_face [Pa] per loaded face -> global force vector (N), full node numbering."""
        f = np.zeros(3 * self.nid.size); val = p_face * self.F["area"] / 4 * self.F["dirn"]
        for n in range(4): np.add.at(f, 3 * self.F["nodes"][:, n] + self.F["ax"], val)
        return f

    def knot_pressure(self, lumen, j):
        """unit (1 Pa) hat function j along `lumen` ('art'|'ven'), evaluated on the loaded faces."""
        f = np.clip((self.F["y"] + M.YT) / (2 * M.YT), 0, 1)
        hat = np.interp(f, KNOTS, np.eye(len(KNOTS))[j])
        return hat * (self.F["art"] if lumen == "art" else ~self.F["art"])

    def rhs_free(self, f):
        """full-node force vector -> free-dof vector (node-major, 3 per node)"""
        return f.reshape(-1, 3)[self.nid[self.free_n]].ravel()

    def to_full(self, u):
        U = np.zeros((self.nid.size, 3)); U[self.nid[self.free_n]] = u.reshape(-1, 3); return U.reshape(self.nshape + (3,))

    def amg(self, **kw):
        import pyamg
        t0 = time.time(); ml = pyamg.smoothed_aggregation_solver(self.A, B=self.rbm(), max_coarse=400, max_levels=12, keep=False,
              presmoother=("block_gauss_seidel", {"sweep": "symmetric"}), postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}), **kw)
        log("  AMG setup %.1fs; hierarchy:\n%s" % (time.time() - t0, str(ml)))
        return ml

    def solve(self, rhs_list, tol=1e-7, ml=None, ckpt=None, ckpt_every=25, maxiter=3000, progress=None):
        """CG preconditioned by one AMG V-cycle.  rhs_list: full-node force vectors.  ckpt: path prefix; the iterate is saved
        every `ckpt_every` iterations (and resumed from it if present).  Returns list of nodal displacement fields (m)."""
        ml = ml or self.amg(); Mp = ml.aspreconditioner(cycle="V"); out = []
        for q, f in enumerate(rhs_list):
            b = self.rhs_free(f); bn = np.linalg.norm(b); x0 = None; cp = None if ckpt is None else "%s_x%02d.npy" % (ckpt, q)
            if cp and os.path.exists(cp): x0 = np.load(cp); log("  rhs %d: resuming from %s" % (q, cp))
            it = [0]; t0 = time.time()
            def cb(xk):
                it[0] += 1
                if it[0] % 5 == 0 or it[0] == 1:
                    r = np.linalg.norm(b - self.A @ xk) / bn
                    msg = "  rhs %d it %4d  rel.res %.3e  (%.0fs)" % (q, it[0], r, time.time() - t0); log(msg)
                    if progress: progress(q, it[0], r)
                if cp and it[0] % ckpt_every == 0: np.save(cp, xk)
            u, info = spla.cg(self.A, b, x0=x0, rtol=tol, maxiter=maxiter, M=Mp, callback=cb)
            r = np.linalg.norm(b - self.A @ u) / bn; log("  rhs %d done: info %d, %d its, true rel.res %.2e, %.0fs" % (q, info, it[0], r, time.time() - t0))
            if progress: progress(q, it[0], r, done=True)
            if cp and os.path.exists(cp): os.remove(cp)
            out.append(self.to_full(u)); self.last_iters = it[0]
        return out

    # ---- post-processing (U in metres) ----
    def lumen_dA(self, U):
        """Area gain dA(y) [m^2] of each lumen per y-layer (cell column), from the wall-normal displacement flux."""
        un = sum(U.reshape(-1, 3)[self.F["nodes"][:, n], self.F["ax"]] for n in range(4)) / 4 * self.F["dirn"]
        dV = un * self.F["area"]; jy = self.F["jy"]; out = {}
        for nm, m in (("art", self.F["art"]), ("ven", ~self.F["art"])):
            out[nm] = np.bincount(jy[m], weights=dV[m], minlength=len(self.yg)) / (self.dy * 1e-3)
        return out

    def top_heave(self, U):
        kz = self.nshape[2] - 1
        return U[:, :, kz, 2], self.gel_n[:, :, kz]

    def strain_vm(self, U):
        """von Mises equivalent strain per element (centroid)."""
        ei, ej, ek = self.eijk; ue = U.reshape(-1, 3)[np.stack([self.nid[ei + o[0], ej + o[1], ek + o[2]] for o in OFFS], 1)]
        hh = [self.dx[ei] * 1e-3, self.dy[ej] * 1e-3, self.dz[ek] * 1e-3]; grad = np.zeros((len(ue), 3, 3))
        for d in range(3):
            grad[:, :, d] = np.einsum("n,enc->ec", (OFFS[:, d] * 2 - 1) / 4.0, ue) / hh[d][:, None]
        eps = (grad + grad.transpose(0, 2, 1)) / 2
        dev = eps - np.trace(eps, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
        out = np.zeros(self.GEL.shape, np.float32); out[self.eijk] = np.sqrt(2 / 3 * np.einsum("eij,eij->e", dev, dev))
        return out

    def node_scalar(self, S):
        """element scalar (GEL shape) -> nodal scalar by averaging the adjacent gel elements (nodal shape)."""
        acc = np.zeros(self.nshape); cnt = np.zeros(self.nshape); nx, ny, nz = self.GEL.shape
        for o in OFFS:
            sl = (slice(o[0], o[0] + nx), slice(o[1], o[1] + ny), slice(o[2], o[2] + nz))
            acc[sl] += np.where(self.GEL, S, 0); cnt[sl] += self.GEL
        return acc / np.maximum(cnt, 1)

    def at(self, U, P, scalar=False):
        """trilinear field at world points P (mm); U nodal (vector last axis, metres) or a nodal scalar with scalar=True."""
        P = np.asarray(P, float)
        ij = np.stack([np.interp(P[..., 0], self.xn, np.arange(len(self.xn))), np.interp(P[..., 1], self.yn, np.arange(len(self.yn))),
                       np.interp(P[..., 2], self.zn, np.arange(len(self.zn)))])
        if scalar: return ndi.map_coordinates(U, ij, order=1, mode="nearest")
        return np.stack([ndi.map_coordinates(U[..., k], ij, order=1, mode="nearest") for k in range(3)], -1)

def cache_path(cache_dir, level, nu, tag=""):
    name = level if isinstance(level, str) else "h%.2f" % level
    return os.path.join(cache_dir, "gel_elastic_%s_nu%04d%s.npz" % (level_tag(name), round(nu * 1000), tag))

def basis(h=0.4, nu=0.49, cache_dir=None, tag="", ckpt=None, progress=None, tol=1e-7):
    """Solve the 2 x len(KNOTS) unit-pressure load cases. h: float (uniform) or level name ('h0.3', 'g0.1').
    Returns (Elastic, UB[lumen][j] in m/Pa).  Each solved load case is checkpointed (ckpt prefix) so a killed run resumes."""
    level = "h%g" % h if not isinstance(h, str) else h
    path = cache_path(cache_dir, level, nu, tag) if cache_dir else None
    if path and os.path.exists(path):
        el = Elastic(level if isinstance(h, str) else h, nu, assemble=False)
        z = np.load(path); UB = {"art": list(z["art"]), "ven": list(z["ven"])}; log("loaded", path); return el, UB
    el = Elastic(level if isinstance(h, str) else h, nu); ml = None; UB = {"art": [], "ven": []}
    for lum in ("art", "ven"):
        for j in range(len(KNOTS)):
            ci = len(UB["art"]) + len(UB["ven"]); prog = (lambda q, it, r, done=False, ci=ci: progress(ci, it, r, done)) if progress else None
            part = None if ckpt is None else "%s_%s%d.npy" % (ckpt, lum, j)
            if part and os.path.exists(part): UB[lum].append(np.load(part)); log("  loaded finished load case", part); continue
            ml = ml or el.amg(); t0 = time.time()
            u = el.solve([el.load_vector(el.knot_pressure(lum, j))], tol=tol, ml=ml, ckpt=None if ckpt is None else "%s_%s%d" % (ckpt, lum, j), progress=prog)[0].astype(np.float32)
            if part: np.save(part, u)
            UB[lum].append(u); log("  solved %s knot %d: %.0fs, %d CG its" % (lum, j, time.time() - t0, el.last_iters))
    if path: np.savez_compressed(path, art=np.stack(UB["art"]), ven=np.stack(UB["ven"]))
    if ckpt:
        for lum in UB:
            for j in range(len(KNOTS)):
                try: os.remove("%s_%s%d.npy" % (ckpt, lum, j))
                except OSError: pass
    return el, UB

def combine(UB, p_art, p_ven):
    """Displacement field for knot pressures p_art[j], p_ven[j] in Pa (E = E_REF)."""
    return sum(p * u for p, u in zip(p_art, UB["art"])) + sum(p * u for p, u in zip(p_ven, UB["ven"]))
