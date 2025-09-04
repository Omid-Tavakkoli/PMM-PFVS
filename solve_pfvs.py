"""
Python implementation of solvePFVS.m.

Key steps (kept faithful to MATLAB logic):
- Grid and geometry (MRST cartGrid/mcomputeGeometry): custom Cartesian indexing with NumPy; no heavy geometry structs.
- Connectivity/extraction (MRST removeDisconnections2/bwconncomp): SciPy ndimage.label (6-connectivity) to keep inlet–outlet connected pores.
- Reduced grid (MRST generateReducedGridYDW): implicit via pore mask; assemble only over pore cells.
- Transmissibility (MRST computeTrans/permTensor): on-the-fly harmonic averages across voxel neighbors (x/y/z) with NumPy.
- Boundary conditions (MRST addBC/boundaryFaces): direct Dirichlet on z-min/z-max faces by modifying diagonal and RHS during assembly.
- Linear solver (MRST incompTPFA + AGMG): SciPy sparse (CSR) system; solve with PyAMG multigrid (if installed) or CG (SciPy) with Jacobi preconditioner.
- File I/O (MATLAB .mat/tifTomat): scipy.io.loadmat (removed now), tifffile/imageio for TIFF stacks with simple threshold/binary handling.
- Postprocessing (MRST faceFlux2cellVelocity): reconstruct cell-centered velocities from face differences; compute K via voxel_size^2 * mean(velocity)/gradP.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import label, distance_transform_edt


def _remove_disconnections2(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """
    Mirror of utils/removeDisconnections2.m for binary volumes.

    MATLAB convention:
    - Input `image` has 1 for solid, 0 for pore.
    - Function flips to pores=True, finds 6-connected components, removes
      components that do not touch both z=0 and z=Nz-1 and those shorter than Nz.
    - Returns image with 1 for solid, 0 for (only) connected pores.

    Returns: (filtered_image, connFlag)
    """
    assert image.ndim == 3, "Expected 3D volume"
    nx, ny, nz = image.shape

    pores = ~image.astype(bool)  # True for pores

    # 6-connectivity structuring element
    st = np.zeros((3, 3, 3), dtype=np.int8)
    st[1, 1, 0] = st[1, 1, 2] = 1  # z neighbors
    st[1, 0, 1] = st[1, 2, 1] = 1  # y neighbors
    st[0, 1, 1] = st[2, 1, 1] = 1  # x neighbors

    labels, num = label(pores, structure=st)

    if num == 0:
        # No pores
        return np.ones_like(image, dtype=np.uint8), False

    # Remove small blobs (< nz voxels), then enforce inlet/outlet connectivity
    keep = np.zeros(num + 1, dtype=bool)  # labels are 1..num

    # Component sizes
    sizes = np.bincount(labels.ravel())
    # Identify for each component if touches z=0 and z=nz-1
    touches_in = np.zeros(num + 1, dtype=bool)
    touches_out = np.zeros(num + 1, dtype=bool)

    # z=0 plane
    plane_in = labels[:, :, 0]
    # z=nz-1 plane
    plane_out = labels[:, :, nz - 1]
    unique_in = np.unique(plane_in[plane_in > 0])
    unique_out = np.unique(plane_out[plane_out > 0])
    touches_in[unique_in] = True
    touches_out[unique_out] = True

    # Keep components that are big enough and touch both inlet and outlet
    for comp in range(1, num + 1):
        if sizes[comp] >= nz and touches_in[comp] and touches_out[comp]:
            keep[comp] = True

    # Build connected pore mask
    connected_pores = keep[labels]

    # Return in original convention: 1=solid, 0=pore
    out = np.ones_like(image, dtype=np.uint8)
    out[connected_pores] = 0
    conn_flag = connected_pores.any()
    return out, bool(conn_flag)


def _harmonic_avg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = (a + b)
    # Avoid divide-by-zero; harmonic average 0 if any side 0
    out = np.zeros_like(a, dtype=np.float64)
    mask = denom > 0
    out[mask] = 2.0 * a[mask] * b[mask] / denom[mask]
    return out


def _assemble_tpfa_system(
    cond: np.ndarray,
    pore_mask: np.ndarray,
    pin: float,
    pout: float,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """
    Assemble TPFA system on Cartesian grid with conductivity `cond`.

    - Unknowns exist only on pore cells (pore_mask True where pore).
    - Dirichlet pressure on z=0 set to pin and z=nz-1 set to pout.
    - No-flow elsewhere and across solid interfaces.

    Returns: (A, b, idx_map)
      - A (n x n) CSR
      - b (n,)
      - idx_map: int array of shape (nx,ny,nz) with -1 for non-pore, else index
    """
    nx, ny, nz = cond.shape
    pore_mask = pore_mask.astype(bool)

    # Map each pore voxel to an unknown index
    idx_map = -np.ones((nx, ny, nz), dtype=np.int64)
    idx_map[pore_mask] = np.arange(pore_mask.sum(), dtype=np.int64)
    n = int(pore_mask.sum())

    if n == 0:
        return sp.csr_matrix((0, 0)), np.zeros((0,), dtype=np.float64), idx_map

    k = cond.astype(np.float64)

    # Lists to accumulate COO entries
    rows = []
    cols = []
    data = []

    # Helper to accumulate symmetric off-diagonal entries and diagonals
    def add_edges(mask_a, mask_b, idx_a, idx_b, ka, kb):
        common = mask_a & mask_b
        if not np.any(common):
            return np.zeros(n, dtype=np.float64)
        ia = idx_a[common]
        ib = idx_b[common]
        kij = _harmonic_avg(ka[common], kb[common])
        # Off-diagonal (symmetric)
        rows.extend(ia.tolist()); cols.extend(ib.tolist()); data.extend((-kij).tolist())
        rows.extend(ib.tolist()); cols.extend(ia.tolist()); data.extend((-kij).tolist())
        # Diagonal contributions
        diag_add = np.zeros(n, dtype=np.float64)
        np.add.at(diag_add, ia, kij)
        np.add.at(diag_add, ib, kij)
        return diag_add

    diag = np.zeros(n, dtype=np.float64)

    # X-direction edges between (i,j,k) and (i+1,j,k)
    if nx > 1:
        mask_a = pore_mask[:-1, :, :]
        mask_b = pore_mask[1:, :, :]
        idx_a = idx_map[:-1, :, :]
        idx_b = idx_map[1:, :, :]
        ka = k[:-1, :, :]
        kb = k[1:, :, :]
        diag += add_edges(mask_a, mask_b, idx_a, idx_b, ka, kb)

    # Y-direction edges between (i,j,k) and (i,j+1,k)
    if ny > 1:
        mask_a = pore_mask[:, :-1, :]
        mask_b = pore_mask[:, 1:, :]
        idx_a = idx_map[:, :-1, :]
        idx_b = idx_map[:, 1:, :]
        ka = k[:, :-1, :]
        kb = k[:, 1:, :]
        diag += add_edges(mask_a, mask_b, idx_a, idx_b, ka, kb)

    # Z-direction edges between (i,j,k) and (i,j,k+1)
    if nz > 1:
        mask_a = pore_mask[:, :, :-1]
        mask_b = pore_mask[:, :, 1:]
        idx_a = idx_map[:, :, :-1]
        idx_b = idx_map[:, :, 1:]
        ka = k[:, :, :-1]
        kb = k[:, :, 1:]
        diag += add_edges(mask_a, mask_b, idx_a, idx_b, ka, kb)

    # Dirichlet boundaries on z-planes: add to diagonal and rhs
    b = np.zeros(n, dtype=np.float64)
    # z=0 plane
    if nz > 0:
        mask_in = pore_mask[:, :, 0]
        if np.any(mask_in):
            idx_in = idx_map[:, :, 0][mask_in]
            kin = k[:, :, 0][mask_in]
            np.add.at(diag, idx_in, kin)
            np.add.at(b, idx_in, kin * pin)
    # z=nz-1 plane
    if nz > 0:
        mask_out = pore_mask[:, :, nz - 1]
        if np.any(mask_out):
            idx_out = idx_map[:, :, nz - 1][mask_out]
            kout = k[:, :, nz - 1][mask_out]
            np.add.at(diag, idx_out, kout)
            np.add.at(b, idx_out, kout * pout)

    # Add diagonal entries to COO
    rows.extend(np.arange(n).tolist())
    cols.extend(np.arange(n).tolist())
    data.extend(diag.tolist())

    A = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    return A, b, idx_map


def _solve_linear_system(A: sp.csr_matrix, b: np.ndarray, tol: float) -> np.ndarray:
    try:
        import pyamg  # noqa: F401
        ml = pyamg.ruge_stuben_solver(A)
        try:
            print(f"Using PyAMG {pyamg.__version__} (Ruge-Stuben)")
        except Exception:
            print("Using PyAMG (Ruge-Stuben)")
        x = ml.solve(b, tol=tol)
        return np.asarray(x, dtype=np.float64)
    except Exception:
        # Use CG with simple Jacobi preconditioner (diagonal)
        M_inv = sp.diags(1.0 / A.diagonal())
        def precond(x):
            return M_inv @ x
        M = spla.LinearOperator(A.shape, matvec=precond)
        x, info = spla.cg(A, b, M=M, atol=0, tol=tol, maxiter=2000)
        if info != 0:
            # Fallback to sparse direct if CG did not converge
            return spla.spsolve(A, b)
        return x


def _reconstruct_fields(
    p_vec: np.ndarray,
    idx_map: np.ndarray,
    cond: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct pressure volume (P) and velocity components (xVel2, yVel2, zVel2)
    on the full Cartesian domain. Non-pore cells have zero values.
    """
    nx, ny, nz = cond.shape
    P = np.zeros((nx, ny, nz), dtype=np.float64)
    mask = idx_map >= 0
    P[mask] = p_vec[idx_map[mask]]

    k = cond.astype(np.float64)

    # Fluxes on faces
    fx = np.zeros((max(nx - 1, 0), ny, nz), dtype=np.float64)
    fy = np.zeros((nx, max(ny - 1, 0), nz), dtype=np.float64)
    fz = np.zeros((nx, ny, max(nz - 1, 0)), dtype=np.float64)

    if nx > 1:
        mask_edge = mask[:-1, :, :] & mask[1:, :, :]
        kij = _harmonic_avg(k[:-1, :, :], k[1:, :, :])
        fx[mask_edge] = kij[mask_edge] * (P[1:, :, :][mask_edge] - P[:-1, :, :][mask_edge])
    if ny > 1:
        mask_edge = mask[:, :-1, :] & mask[:, 1:, :]
        kij = _harmonic_avg(k[:, :-1, :], k[:, 1:, :])
        fy[mask_edge] = kij[mask_edge] * (P[:, 1:, :][mask_edge] - P[:, :-1, :][mask_edge])
    if nz > 1:
        mask_edge = mask[:, :, :-1] & mask[:, :, 1:]
        kij = _harmonic_avg(k[:, :, :-1], k[:, :, 1:])
        fz[mask_edge] = kij[mask_edge] * (P[:, :, 1:][mask_edge] - P[:, :, :-1][mask_edge])

    # Average adjacent face fluxes to cell-centered velocities
    xVel2 = np.zeros_like(P)
    yVel2 = np.zeros_like(P)
    zVel2 = np.zeros_like(P)

    if nx > 1:
        xVel2[1:-1, :, :] = 0.5 * (fx[1:, :, :] + fx[:-1, :, :])
        xVel2[0, :, :] = fx[0, :, :]
        xVel2[-1, :, :] = fx[-1, :, :]
    if ny > 1:
        yVel2[:, 1:-1, :] = 0.5 * (fy[:, 1:, :] + fy[:, :-1, :])
        yVel2[:, 0, :] = fy[:, 0, :]
        yVel2[:, -1, :] = fy[:, -1, :]
    if nz > 1:
        zVel2[:, :, 1:-1] = 0.5 * (fz[:, :, 1:] + fz[:, :, :-1])
        zVel2[:, :, 0] = fz[:, :, 0]
        zVel2[:, :, -1] = fz[:, :, -1]

    # Zero out velocities in non-pore cells
    xVel2[~mask] = 0.0
    yVel2[~mask] = 0.0
    zVel2[~mask] = 0.0

    return P, xVel2, yVel2, zVel2


def _compute_fdgpa_conductivity(binary_solid: np.ndarray, alpha: float) -> np.ndarray:
    """
    Compute FDGPA/FDGPAYD-style conductivity from distance transform.
    binary_solid: 1=solid, 0=pore.
    Returns full 3D conductivity field D (float64).
    """
    pores = (binary_solid == 0)
    # Distance to nearest solid for pore voxels (Euclidean distance in voxel units)
    D = distance_transform_edt(pores).astype(np.float64)
    if not np.any(pores):
        return np.zeros_like(D, dtype=np.float64)

    # Propagate local maxima (FindWW2/calcDmax-style):
    # Initialize Dmax with D, then iteratively let each voxel inherit the
    # maximum Dmax of any neighbor that has strictly larger D value.
    Dmax = D.copy()

    # 26-neighborhood offsets
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1)
                          for dy in (-1, 0, 1)
                          for dz in (-1, 0, 1)
                          if not (dx == 0 and dy == 0 and dz == 0)]

    # Iterate until convergence or reasonable cap
    max_iter = int(max(1, min(512, np.ceil(D.max()))))
    for _ in range(max_iter):
        updated = False
        for dx, dy, dz in offsets:
            # Build slices for shift
            xs = slice(max(0, dx), D.shape[0] + min(0, dx))
            ys = slice(max(0, dy), D.shape[1] + min(0, dy))
            zs = slice(max(0, dz), D.shape[2] + min(0, dz))

            xsn = slice(max(0, -dx), D.shape[0] + min(0, -dx))
            ysn = slice(max(0, -dy), D.shape[1] + min(0, -dy))
            zsn = slice(max(0, -dz), D.shape[2] + min(0, -dz))

            # Masks and neighbors
            pore_here = pores[xs, ys, zs]
            D_here = D[xs, ys, zs]
            Dmax_here = Dmax[xs, ys, zs]

            D_nb = D[xsn, ysn, zsn]
            Dmax_nb = Dmax[xsn, ysn, zsn]

            # Only for pores and strictly increasing D along neighbor
            inc = pore_here & (D_nb > D_here)
            if not np.any(inc):
                continue
            new_vals = np.maximum(Dmax_here[inc], Dmax_nb[inc])
            if np.any(new_vals > Dmax_here[inc]):
                Dmax_here[inc] = new_vals
                Dmax[xs, ys, zs] = Dmax_here
                updated = True
        if not updated:
            break

    # Conductivity formula: alpha/8*(2*Dmax*D - D^2) on pores, 0 in solids
    Dcond = np.zeros_like(D, dtype=np.float64)
    Dcond[pores] = (alpha / 8.0) * (2.0 * Dmax[pores] * D[pores] - D[pores] ** 2)
    Dcond[Dcond < 0] = 0.0
    return Dcond


def solve_pfvs(
    geo_smaller: np.ndarray,
    voxel_size: float,
    alpha: float,
    gradk: int,
    fdgpa: int,
    fdgpa_yd: int,
    micropore: int,
    pin: float,
    pout: float,
    cond_flag: int,
    cond: np.ndarray | None,
    solver_tol: float | None = None,
    solver_dtype: str | None = None,
):

    nx, ny, nz = geo_smaller.shape

    # Porosity from original binary (1=solid, 0=pore)
    phi = 1.0 - float(geo_smaller.sum()) / float(geo_smaller.size)

    # Micropore path: use full grid
    if micropore:
        # Here, permeability equals binary pores (0 -> 0, 1 -> 1) after thresholding below 0.5 to zero in MATLAB
        rock_perm = (geo_smaller.astype(float) >= 0.5).astype(float)
        phi_eff = phi
        filtered_geo = geo_smaller.copy()
    else:
        # Remove disconnections, keep only pores connecting inlet/outlet
        filtered_geo, conn_flag = _remove_disconnections2(geo_smaller)
        if not conn_flag:
            K = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
            vel = [np.zeros_like(geo_smaller, dtype=float)] * 3
            P = np.zeros_like(geo_smaller, dtype=float)
            phi_eff = 0.0
            return K, vel, P, phi, phi_eff
        phi_eff = 1.0 - float(filtered_geo.sum()) / float(filtered_geo.size)

    # Conductivity field D
    if cond_flag:
        assert cond is not None, "cond_flag=1 requires 'cond' field"
        D = cond.astype(float)
    else:
        # Build D internally from flags
        D = None
        if gradk:
            # Pre-solve with unit conductivity on pores to get velocity magnitude per cell
            pore_mask = (filtered_geo == 0)
            unit_cond = np.zeros_like(filtered_geo, dtype=np.float64)
            unit_cond[pore_mask] = 1.0
            A0, b0, idx0 = _assemble_tpfa_system(unit_cond, pore_mask, pin, pout)
            p0 = _solve_linear_system(A0, b0, tol=1e-8)
            P0, vx0, vy0, vz0 = _reconstruct_fields(p0, idx0, unit_cond)
            vm0 = np.zeros_like(P0)
            vm0[pore_mask] = np.abs(vx0[pore_mask]) + np.abs(vy0[pore_mask]) + np.abs(vz0[pore_mask])
            D = vm0.astype(np.float64)
        if (not gradk) and (fdgpa or fdgpa_yd):
            # Distance-transform based model
            D = _compute_fdgpa_conductivity(filtered_geo.astype(np.uint8), alpha=float(alpha))
        if D is None:
            # Fallback: uniform conductivity in pores
            D = np.zeros_like(filtered_geo, dtype=np.float64)
            D[filtered_geo == 0] = 1.0

    # Rock permeability on pores
    pore_mask = filtered_geo == 0  # pores
    # In MATLAB, rock.perm = double(D(geoSmaller==0));
    # For assembly on full grid, we carry full 3D cond field.
    cond_field = D

    # Optional dtype control
    use_float32 = (solver_dtype == "float32")

    # Assemble TPFA linear system on pore grid
    A, b, idx_map = _assemble_tpfa_system(cond_field, pore_mask, pin, pout)
    if use_float32:
        A = A.astype(np.float32)
        b = b.astype(np.float32)
    if A.shape[0] == 0:
        K = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
        vel = [np.zeros_like(geo_smaller, dtype=float)] * 3
        P = np.zeros_like(geo_smaller, dtype=float)
        return K, vel, P, phi, phi_eff

    # Solver tolerance
    tol = float(solver_tol) if solver_tol is not None else 1e-8
    p_vec = _solve_linear_system(A, b, tol)

    # Reconstruct fields
    P, xVel2, yVel2, zVel2 = _reconstruct_fields(p_vec, idx_map, cond_field)

    # Map to metrics
    # Compute inlet/outlet average pressures on z-planes (exclude zeros)
    Pin_plane = P[:, :, 0]
    Pout_plane = P[:, :, nz - 1]
    pin_vals = Pin_plane[Pin_plane > 0]
    pout_vals = Pout_plane[Pout_plane > 0]
    if pin_vals.size == 0 or pout_vals.size == 0:
        gradP = (pin - pout) / max(nz - 1, 1)
    else:
        Pin_avg = float(pin_vals.mean())
        Pout_avg = float(pout_vals.mean())
        gradP = (Pin_avg - Pout_avg) / max(nz - 1, 1)

    vRMS2 = np.sqrt(xVel2**2 + yVel2**2 + zVel2**2)

    # Convert to Darcy (x1e12)
    scale = (voxel_size**2) * 1.0e12
    mean_vrms = float(vRMS2.mean()) if vRMS2.size > 0 else 0.0
    mean_x = float(xVel2.mean()) if xVel2.size > 0 else 0.0
    mean_y = float(yVel2.mean()) if yVel2.size > 0 else 0.0
    mean_z = float(zVel2.mean()) if zVel2.size > 0 else 0.0

    if gradP == 0.0:
        Kscalar = Kzx = Kzy = Kzz = 0.0
    else:
        Kscalar = scale * (mean_vrms / gradP)
        Kzx = scale * (mean_x / gradP)
        Kzy = scale * (mean_y / gradP)
        Kzz = scale * (mean_z / gradP)

    K = np.array([Kscalar, Kzx, Kzy, Kzz], dtype=float)
    vel = [xVel2, yVel2, zVel2]
    return K, vel, P, phi, phi_eff


__all__ = [
    "solve_pfvs",
]


