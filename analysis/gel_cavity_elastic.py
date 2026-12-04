#!/usr/bin/env python3
"""Quasi-static linear elasticity of the GelMA body on the real (voxelised STL) cavity.

Method
  * 8-node trilinear hexahedra on the voxel grid (one element per gel voxel, side h).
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

def domain(h):
    xg = np.arange(-19 + h / 2, 19, h) + 0.0113; yg = np.arange(-19.5 + h / 2, 19.5, h) + 0.0071
    zg = (M.ZTOP - h / 2 - h * np.arange(400))[::-1]; zg = zg[zg > M.FLOOR - 2 * h]
    SOL = np.zeros((len(xg), len(yg), len(zg)), bool)
    for k, zz in enumerate(zg): SOL[:, :, k], _ = C.slice_mask(2, zz, xg, yg)
    X, Y, Z = np.meshgrid(xg, yg, zg, indexing="ij")
    LMk = C._in_lumen(X, Y, Z)
    cand = ~SOL & (np.hypot(X, Y) < M.RIN + 0.3) & ~LMk
    lab, _ = ndi.label(cand); GEL = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return dict(h=h, xg=xg, yg=yg, zg=zg, SOL=SOL, GEL=GEL, DIR=LMk & ~SOL, X=X, Y=Y, Z=Z)

def element_matrices(h):
    """K_G (per unit shear modulus) and K_L (per unit lambda), 24x24, cube of side h. dof = 3*node + comp."""
    gp = np.array([-1, 1]) / np.sqrt(3); nodes = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * 2 - 1
    KG = np.zeros((24, 24)); g = np.zeros(24); V = h ** 3; w = V / 8
    Dm = np.diag([2, 2, 2, 1, 1, 1.0])
    for a in gp:
        for b in gp:
            for c in gp:
                xi = np.array([a, b, c])
                dN = np.zeros((8, 3))
                for n in range(8):
                    for d in range(3):
                        o = [k for k in range(3) if k != d]
                        dN[n, d] = nodes[n, d] / 8 * (1 + nodes[n, o[0]] * xi[o[0]]) * (1 + nodes[n, o[1]] * xi[o[1]]) * (2 / h)
                B = np.zeros((6, 24))
                for n in range(8):
                    B[0, 3 * n] = dN[n, 0]; B[1, 3 * n + 1] = dN[n, 1]; B[2, 3 * n + 2] = dN[n, 2]
                    B[3, 3 * n] = dN[n, 1]; B[3, 3 * n + 1] = dN[n, 0]
                    B[4, 3 * n + 1] = dN[n, 2]; B[4, 3 * n + 2] = dN[n, 1]
                    B[5, 3 * n] = dN[n, 2]; B[5, 3 * n + 2] = dN[n, 0]
                KG += w * B.T @ Dm @ B
                g += w * (B[0] + B[1] + B[2])
    return KG, np.outer(g, g) / V

OFFS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])

class Elastic:
    def __init__(self, h):
        t0 = time.time(); d = domain(h); self.__dict__.update(d)
        GEL = self.GEL; nx, ny, nz = GEL.shape; self.nshape = (nx + 1, ny + 1, nz + 1)
        nid = np.arange(np.prod(self.nshape)).reshape(self.nshape)
        ei, ej, ek = np.where(GEL); self.eijk = (ei, ej, ek)
        conn = np.stack([nid[ei + o[0], ej + o[1], ek + o[2]] for o in OFFS], 1)          # nel, 8
        self.conn = conn
        dof = (3 * conn[:, :, None] + np.arange(3)[None, None, :]).reshape(len(conn), 24)
        self.dof = dof
        KG, KL = element_matrices(h * 1e-3)
        nd = 3 * nid.size
        def asm(Ke):
            A = sp.csr_matrix((nd, nd))
            for c0 in range(0, len(dof), 40000):
                dd = dof[c0:c0 + 40000]
                r = np.repeat(dd, 24, axis=1).ravel(); c = np.tile(dd, (1, 24)).ravel()
                A = A + sp.csr_matrix((np.tile(Ke.ravel(), len(dd)), (r, c)), shape=(nd, nd))
            return A
        self.KG = asm(KG); self.KL = asm(KL)
        # fixed nodes: touch any plastic voxel
        fixed = np.zeros(self.nshape, bool); gn = np.zeros(self.nshape, bool)
        for o in OFFS:
            fixed[o[0]:o[0] + nx, o[1]:o[1] + ny, o[2]:o[2] + nz] |= self.SOL
            gn[o[0]:o[0] + nx, o[1]:o[1] + ny, o[2]:o[2] + nz] |= GEL
        self.free_n = gn & ~fixed; self.gel_n = gn
        fd = np.where(self.free_n.ravel())[0]; self.free = (3 * fd[:, None] + np.arange(3)).ravel()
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
                yb = self.yg[ib[:, 1]]; xb = self.xg[ib[:, 0]]
                faces.append(dict(nodes=fn, ax=np.full(len(fn), ax), dirn=np.full(len(fn), -sgn), y=yb, art=xb < M.XC))
        self.F = {k: np.concatenate([f[k] for f in faces]) for k in faces[0]}
        self.nid = nid
        log("elastic h=%.2f: %d elements, %d free dofs, %d loaded faces (%.1fs)" % (h, len(conn), len(self.free), len(self.F["y"]), time.time() - t0))

    def load_vector(self, p_face):
        """p_face [Pa] per loaded face -> global force vector (N)."""
        f = np.zeros(3 * self.nid.size); a = (self.h * 1e-3) ** 2
        val = p_face * a / 4 * self.F["dirn"]
        for n in range(4): np.add.at(f, 3 * self.F["nodes"][:, n] + self.F["ax"], val)
        return f

    def knot_pressure(self, lumen, j):
        """unit (1 Pa) hat function j along `lumen` ('art'|'ven'), evaluated on the loaded faces."""
        f = np.clip((self.F["y"] + M.YT) / (2 * M.YT), 0, 1)
        hat = np.interp(f, KNOTS, np.eye(len(KNOTS))[j])
        return hat * (self.F["art"] if lumen == "art" else ~self.F["art"])

    def solve(self, rhs_list, nu, E=E_REF, tol=1e-7):
        G = E / (2 * (1 + nu)); lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        K = (G * self.KG + lam * self.KL)[self.free][:, self.free].tocsr()
        dinv = 1 / K.diagonal(); Mi = spla.LinearOperator(K.shape, lambda v: dinv * v)
        out = []
        for f in rhs_list:
            it = [0]
            def cb(xk): it[0] += 1
            u, info = spla.cg(K, f[self.free], rtol=tol, maxiter=40000, M=Mi, callback=cb)
            U = np.zeros(3 * self.nid.size); U[self.free] = u; out.append(U.reshape(self.nshape + (3,)))
            self.last_iters = it[0]
            if info: log("  CG did not converge", info)
        return out

    # ---- post-processing (U in metres) ----
    def lumen_dA(self, U):
        """Area gain dA(y) [m^2] of each lumen per y-layer, from the wall-normal displacement flux."""
        un = sum(U.reshape(-1, 3)[self.F["nodes"][:, n], self.F["ax"]] for n in range(4)) / 4 * self.F["dirn"]
        dV = un * (self.h * 1e-3) ** 2
        jy = np.round((self.F["y"] - self.yg[0]) / self.h).astype(int)
        out = {}
        for nm, m in (("art", self.F["art"]), ("ven", ~self.F["art"])):
            out[nm] = np.bincount(jy[m], weights=dV[m], minlength=len(self.yg)) / (self.h * 1e-3)
        return out

    def top_heave(self, U):
        kz = self.nshape[2] - 1
        return U[:, :, kz, 2], self.gel_n[:, :, kz]

    def strain_vm(self, U):
        """von Mises equivalent strain per element (centroid)."""
        h = self.h * 1e-3; ue = U.reshape(-1, 3)[self.conn]                                # nel,8,3
        grad = np.zeros((len(ue), 3, 3))
        for d in range(3):
            sgn = (OFFS[:, d] * 2 - 1) / (4 * h)
            grad[:, :, d] = np.einsum("n,enc->ec", sgn, ue)
        eps = (grad + grad.transpose(0, 2, 1)) / 2
        dev = eps - np.trace(eps, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
        out = np.zeros(self.GEL.shape, np.float32); out[self.eijk] = np.sqrt(2 / 3 * np.einsum("eij,eij->e", dev, dev))
        return out

    def at(self, U, P):
        """trilinear displacement at world points P (mm) -> metres."""
        ij = np.stack([(P[..., 0] - (self.xg[0] - self.h / 2)) / self.h, (P[..., 1] - (self.yg[0] - self.h / 2)) / self.h, (P[..., 2] - (self.zg[0] - self.h / 2)) / self.h])
        return np.stack([ndi.map_coordinates(U[..., k], ij, order=1, mode="nearest") for k in range(3)], -1)

def basis(h=0.4, nu=0.49, cache_dir=None, tag=""):
    """Solve the 2 x len(KNOTS) unit-pressure load cases. Returns (Elastic, UB[lumen][j] in m/Pa)."""
    path = os.path.join(cache_dir, "gel_elastic_h%03d_nu%04d%s.npz" % (round(h * 100), round(nu * 1000), tag)) if cache_dir else None
    el = Elastic(h)
    if path and os.path.exists(path):
        z = np.load(path); UB = {"art": list(z["art"]), "ven": list(z["ven"])}; log("loaded", path); return el, UB
    UB = {}
    for lum in ("art", "ven"):
        rhs = [el.load_vector(el.knot_pressure(lum, j)) for j in range(len(KNOTS))]
        t0 = time.time(); UB[lum] = [u.astype(np.float32) for u in el.solve(rhs, nu)]
        log("  solved %s basis (nu=%.3f): %.1fs, last CG its %d" % (lum, nu, time.time() - t0, el.last_iters))
    if path: np.savez_compressed(path, art=np.stack(UB["art"]), ven=np.stack(UB["ven"]))
    return el, UB

def combine(UB, p_art, p_ven):
    """Displacement field for knot pressures p_art[j], p_ven[j] in Pa (E = E_REF)."""
    return sum(p * u for p, u in zip(p_art, UB["art"])) + sum(p * u for p, u in zip(p_ven, UB["ven"]))
