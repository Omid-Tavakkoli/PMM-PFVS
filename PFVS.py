from __future__ import annotations

import numpy as np
from scipy.io import loadmat
import argparse
import os

try:
    from .solve_pfvs import solve_pfvs
except Exception:
    # Support running as a standalone script
    from solve_pfvs import solve_pfvs


def _auto_pick_volume(matdict: dict) -> str:
    # Deprecated: MAT support removed
    raise RuntimeError("MAT input not supported. Provide a .tif/.tiff volume.")


def _parse_input_txt(paths=("input.txt", "../input.txt")):
    cfg = {}
    for p in paths:
        if os.path.isfile(p):
            with open(p, "r") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    if "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    # Strip inline comments after the value
                    v = v.split("#", 1)[0].strip()
                    cfg[k.strip().lower()] = v
            break
    return cfg


def _parse_bool(val, default=False):
    if val is None:
        return bool(default)
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    try:
        return bool(int(s))
    except Exception:
        return bool(default)


def _load_tiff(path: str, cfg: dict) -> np.ndarray:
    # Try tifffile first, then imageio.v3
    vol = None
    try:
        import tifffile as tiff  # type: ignore
        vol = tiff.imread(path)
    except Exception:
        try:
            import imageio.v3 as iio  # type: ignore
            vol = iio.imread(path)
        except Exception as e:
            raise RuntimeError("Reading TIFF requires 'tifffile' or 'imageio' package") from e

    vol = np.asarray(vol)
    # Ensure 3D (z,y,x)
    if vol.ndim == 2:
        vol = vol[None, ...]
    if vol.ndim != 3:
        raise RuntimeError(f"TIFF volume must be 3D, got shape {vol.shape}")

    # Assume TIFF is stacked as (z,y,x) and convert to (x,y,z)
    vol_xyz = np.transpose(vol, (2, 1, 0))

    # Binary TIFF expected with pore=0, solid=1. If not strictly binary, threshold at midpoint.
    if vol_xyz.dtype == np.bool_:
        dom = vol_xyz.astype(np.uint8)
    else:
        unique_vals = np.unique(vol_xyz)
        if unique_vals.size == 2 and set(unique_vals.tolist()) <= {0, 1}:
            dom = vol_xyz.astype(np.uint8)
        else:
            v = vol_xyz.astype(np.float64)
            if np.issubdtype(vol_xyz.dtype, np.floating):
                thr = 0.5
            else:
                info = np.iinfo(vol_xyz.dtype) if np.issubdtype(vol_xyz.dtype, np.integer) else None
                thr = (info.max / 2.0) if info is not None else float(v.max() / 2.0)
            dom = (v >= thr).astype(np.uint8)
    return dom


def _load_raw(path: str, cfg: dict) -> np.ndarray:
    # Expect uint8 raw with explicit sizes provided as filesize_x, filesize_y, filesize_z
    try:
        dx = int(cfg.get("filesize_x"))
        dy = int(cfg.get("filesize_y"))
        dz = int(cfg.get("filesize_z"))
    except Exception as e:
        raise RuntimeError("filesize_x, filesize_y, filesize_z must be provided for .raw files") from e

    arr = np.fromfile(path, dtype=np.uint8)
    expected = dz * dy * dx
    if arr.size != expected:
        raise RuntimeError(f"RAW size mismatch: got {arr.size} bytes, expected {expected} for dims {dz}x{dy}x{dx}")
    vol_zyx = arr.reshape((dz, dy, dx))
    # Convert to (x,y,z)
    vol_xyz = np.transpose(vol_zyx, (2, 1, 0))

    # Binary expected with pore=0, solid=1. If not strictly binary, threshold at 127
    unique_vals = np.unique(vol_xyz)
    if unique_vals.size == 2 and set(unique_vals.tolist()) <= {0, 1}:
        dom = vol_xyz.astype(np.uint8)
    else:
        dom = (vol_xyz >= 127).astype(np.uint8)
    return dom


def _load_any_volume(path: str, crop: list[int] | None, cfg: dict) -> np.ndarray:
    lower = path.lower()
    if lower.endswith(".tif") or lower.endswith(".tiff"):
        domain = _load_tiff(path, cfg)
    elif lower.endswith(".raw"):
        domain = _load_raw(path, cfg)
    else:
        raise RuntimeError("Unsupported input format. Use .tif/.tiff or .raw (uint8)")

    if crop is not None:
        nx, ny, nz = crop
        domain = domain[:nx, :ny, :nz]
    return domain


def main():
    parser = argparse.ArgumentParser(description="Run primal-grid PFVS on a TIFF volume")
    parser.add_argument("--mat", type=str, default="../domain.tif", help="Path to TIFF stack (default: ../domain.tif)")
    parser.add_argument("--crop", type=int, nargs=3, metavar=("NX", "NY", "NZ"), default=None, help="Crop sizes along x y z (optional)")
    parser.add_argument("--pin", type=float, default=1.0, help="Inlet pressure at z=0")
    parser.add_argument("--pout", type=float, default=0.0, help="Outlet pressure at z=end")
    parser.add_argument("--voxel", type=float, default=1e-6, help="Voxel size in meters")
    args = parser.parse_args()

    # Read input.txt if present and override defaults/args where specified
    cfg = _parse_input_txt()

    # Prefer 'filename' from input.txt; fallback to legacy 'mat' or CLI
    mat_path = cfg.get("filename", cfg.get("mat", args.mat))
    # Prefer 'resolution' (microns/voxel) → convert to meters; fallback to 'voxel' (meters) or CLI
    if cfg.get("resolution", None) is not None:
        voxel_size = float(cfg.get("resolution")) * 1e-6
    else:
        voxel_size = float(cfg.get("voxel", args.voxel))
    pin = float(cfg.get("pin", args.pin))
    pout = float(cfg.get("pout", args.pout))
    crop_str = cfg.get("crop", None)
    if crop_str and not args.crop:
        try:
            parts = [int(x) for x in crop_str.replace(",", " ").split()]
            if len(parts) == 3:
                args.crop = parts  # reuse args handling below
        except Exception:
            pass

    domain = _load_any_volume(mat_path, args.crop, cfg)

    alpha = float(cfg.get("alpha", 1))
    gradk = int(_parse_bool(cfg.get("gradk", 0)))
    fdgpa = int(_parse_bool(cfg.get("fdgpa", 1)))
    fdgpa_yd = int(_parse_bool(cfg.get("fdgpa_yd", 0)))
    micropore = int(_parse_bool(cfg.get("micropore", 0)))
    cond_flag = int(_parse_bool(cfg.get("cond_flag", 1)))

    # Conductivity
    cond = None
    if cond_flag:
        cond_mat_path = cfg.get("cond_mat", None)
        cond_var = cfg.get("cond_var", None)
        if cond_mat_path:
            cdata = loadmat(cond_mat_path)
            cvar = cond_var or _auto_pick_volume(cdata)
            cvol = cdata[cvar]
            if cvol.ndim != 3:
                raise RuntimeError(f"Conductivity var '{cvar}' is not 3D")
            dx, dy, dz = domain.shape
            cond = cvol[:dx, :dy, :dz].astype(float)
        else:
            cond = (~domain.astype(bool)).astype(float)

    K, vel, P, phi, phi_eff = solve_pfvs(
        domain.astype(np.uint8),
        voxel_size,
        alpha,
        gradk,
        fdgpa,
        fdgpa_yd,
        micropore,
        pin,
        pout,
        cond_flag,
        cond,
        solver_tol=float(cfg.get("solver_tol", 1e-8)) if cfg.get("solver_tol", None) is not None else None,
        solver_dtype=str(cfg.get("solver_dtype", "float64")).lower() if cfg.get("solver_dtype", None) is not None else None,
    )

    k_form = f"{K[0]:.4f}"
    kcomps_form = ", ".join(f"{v:.4f}" for v in K[1:])
    phi_form = f"{phi:.4f}"
    phieff_form = f"{phi_eff:.4f}"
    print("Permeability (Darcy):", k_form)
    #print("K components (Kzx, Kzy, Kzz):", f"[{kcomps_form}]")
    #print("phi:", phi_form) #"phiEff:", phieff_form)


if __name__ == "__main__":
    main()
