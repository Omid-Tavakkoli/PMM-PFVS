import os
import sys
import re
import multiprocessing as mp
from typing import List

import numpy as np
from skimage import measure

import PMM as pmm
import PFVS as pfvs
from solve_pfvs import solve_pfvs
import glob
import matplotlib.pyplot as plt
import seaborn as sns


def _read_params() -> dict:
    return pmm.read_input_params("input.txt")



def _load_saved_comb_raw_xyz(path: str, width: int, height: int, depth: int) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.uint8)
    expected = depth * height * width
    if arr.size != expected:
        raise RuntimeError(f"RAW size mismatch for saved comb file: got {arr.size}, expected {expected}")
    vol_zyx = arr.reshape((depth, height, width))
    vol_xyz = np.transpose(vol_zyx, (2, 1, 0))
    return vol_xyz


def _run_pmm_and_filter_then_pfvs():
    runtime = pmm._validate_and_read_input()
    params = runtime["params"]
    domain_full = runtime["domain_full"]
    theta = runtime["theta"]
    sigma = runtime["sigma"]  # unused here, but kept for completeness
    resolution = runtime["resolution"]  # microns/voxel
    num_workers = int(params.get("num_threads", mp.cpu_count()))
    width = runtime["width"]
    height = runtime["height"]
    depth = runtime["depth"]

    pmm.main()

    # Collect saved images produced by PMM
    saved_files: List[str] = sorted(
        [os.path.abspath(p) for p in glob.glob("result_sat*.raw")]
    )

    # Read PFVS config and constants once
    cfg = pfvs._parse_input_txt()
    if cfg.get("resolution", None) is not None:
        voxel_size_m = float(cfg.get("resolution")) * 1e-6
    else:
        voxel_size_m = float(cfg.get("voxel", 1e-6))

    alpha = 1.0
    gradk = 0
    fdgpa = 1
    fdgpa_yd = 0
    micropore = 1 if str(cfg.get("micropore", 0)).strip().lower() in ("1", "true", "yes", "y", "on") else 0
    cond_flag = 1 if str(cfg.get("cond_flag", 1)).strip().lower() in ("1", "true", "yes", "y", "on") else 0
    pin = float(cfg.get("pin", 1.0))
    pout = float(cfg.get("pout", 0.0))

    # 1) Absolute permeability on original filename volume
    orig_path = cfg.get("filename")
    if not orig_path:
        raise RuntimeError("'filename' must be set in input.txt for PFVS runs")
    print(f"Computing absolute permeability on porous domain: {os.path.basename(orig_path)}")
    dom_abs = pfvs._load_any_volume(orig_path, None, cfg).astype(np.uint8)
    cond_abs = (~dom_abs.astype(bool)).astype(float) if cond_flag else None
    K_abs, _, _, _, _ = solve_pfvs(
        dom_abs,
        voxel_size_m,
        alpha,
        gradk,
        fdgpa,
        fdgpa_yd,
        micropore,
        pin,
        pout,
        cond_flag,
        cond_abs,
        solver_tol=float(cfg.get("solver_tol", 1e-8)) if cfg.get("solver_tol", None) is not None else None,
        solver_dtype=str(cfg.get("solver_dtype", "float64")).lower() if cfg.get("solver_dtype", None) is not None else None,
    )
    abs_perm = float(K_abs[0])
    print(f"Absolute permeability (Darcy): {abs_perm:.6f}")

    # Prepare results file with informative header (same style as simulation=2)
    results_path = os.path.abspath("results_relative_permeability.txt")
    header_lines = []
    header_lines.append("simulation = 3: Running PMM then PFVS to compute relative permeability ...")
    header_lines.append("input parameters loaded from input.txt")
    header_lines.append("Input Parameters:")
    header_lines.append(f"Input file: {orig_path}")
    header_lines.append(f"File size: {width} x {height} x {depth}")
    header_lines.append(f"Image resolution: {resolution} micro meter")
    header_lines.append("====================================")
    # Use already-loaded domain to compute porosity
    pores0 = int(np.sum(domain_full == 0))
    solids1 = int(np.sum(domain_full == 1))
    denom0 = pores0 + solids1
    por0 = (pores0 / denom0) if denom0 > 0 else 0.0
    header_lines.append("Image loaded successfully")
    header_lines.append(f"Porous domain porosity: {por0:.6f}")
    header_lines.append("=====================================")

    with open(results_path, "w") as fp:
        for line in header_lines:
            fp.write(line + "\n")
        fp.write("absolute_permeability\t{:.6f}\n".format(abs_perm))
        fp.write("S_w\tnwp_effective_perm\twp_effective_perm\tnwp_relative_perm\twp_relative_perm\n")

    if not saved_files:
        print("No images were saved; skipping PFVS on saturation states.")
        return

    # 2) For each saved file, compute effective and relative permeabilities for NWP and WP
    sat_re = re.compile(r"result_sat([0-9]*\.[0-9]+)\.raw")
    sats_all: list[float] = []
    nwp_rel_all: list[float] = []
    wp_rel_all: list[float] = []
    for raw_path in saved_files:
        domain_full_xyz = _load_saved_comb_raw_xyz(raw_path, width, height, depth).astype(np.uint8)

        # Extract saturation from filename
        m = sat_re.search(os.path.basename(raw_path))
        if not m:
            print("  Warning: could not parse saturation from filename; skipping.")
            continue
        saturation = float(m.group(1))
        print(f"Running PFVS on saturation {saturation:.4f} ...")

        # NWP effective permeability: values > 0 -> 1 (0 stays 0)
        dom_nwp = (domain_full_xyz > 0).astype(np.uint8)
        cond_nwp = (~dom_nwp.astype(bool)).astype(float) if cond_flag else None
        K_nwp, _, _, _, _ = solve_pfvs(
            dom_nwp,
            voxel_size_m,
            alpha,
            gradk,
            fdgpa,
            fdgpa_yd,
            micropore,
            pin,
            pout,
            cond_flag,
            cond_nwp,
            solver_tol=float(cfg.get("solver_tol", 1e-8)) if cfg.get("solver_tol", None) is not None else None,
            solver_dtype=str(cfg.get("solver_dtype", "float64")).lower() if cfg.get("solver_dtype", None) is not None else None,
        )
        nwp_eff = float(K_nwp[0])

        # WP effective permeability: 0->3, 1->0, then >0->1
        dom_wp = domain_full_xyz.copy()
        dom_wp[dom_wp == 0] = 3
        dom_wp[dom_wp == 1] = 0
        dom_wp[dom_wp > 0] = 1
        dom_wp = dom_wp.astype(np.uint8)
        cond_wp = (~dom_wp.astype(bool)).astype(float) if cond_flag else None
        K_wp, _, _, _, _ = solve_pfvs(
            dom_wp,
            voxel_size_m,
            alpha,
            gradk,
            fdgpa,
            fdgpa_yd,
            micropore,
            pin,
            pout,
            cond_flag,
            cond_wp,
            solver_tol=float(cfg.get("solver_tol", 1e-8)) if cfg.get("solver_tol", None) is not None else None,
            solver_dtype=str(cfg.get("solver_dtype", "float64")).lower() if cfg.get("solver_dtype", None) is not None else None,
        )
        wp_eff = float(K_wp[0])

        # Relative permeabilities
        nwp_rel = (nwp_eff / abs_perm) if abs_perm != 0.0 else 0.0
        wp_rel = (wp_eff / abs_perm) if abs_perm != 0.0 else 0.0

        with open(results_path, "a") as fp:
            fp.write(f"{saturation:.4f}\t{nwp_eff:.6f}\t{wp_eff:.6f}\t{nwp_rel:.6f}\t{wp_rel:.6f}\n")
        print(f"  sat={saturation:.4f}  nwp_eff={nwp_eff:.6f}  wp_eff={wp_eff:.6f}  nwp_rel={nwp_rel:.6f}  wp_rel={wp_rel:.6f}")
        print("=====================================")

        # Collect for plotting
        sats_all.append(float(saturation))
        nwp_rel_all.append(float(nwp_rel))
        wp_rel_all.append(float(wp_rel))

    # Plot relative permeabilities vs saturation (filter out zeros)
    if sats_all:
        sns.set(style="white")
        palette = sns.color_palette("muted")
        sats_nwp = [s for s, r in zip(sats_all, nwp_rel_all) if r != 0.0]
        nwp_vals = [r for r in nwp_rel_all if r != 0.0]
        sats_wp = [s for s, r in zip(sats_all, wp_rel_all) if r != 0.0]
        wp_vals = [r for r in wp_rel_all if r != 0.0]

        plt.figure()
        if sats_nwp:
            plt.plot(sats_nwp, nwp_vals, linestyle="-", marker="o", color=palette[1], label="NWP")
        if sats_wp:
            plt.plot(sats_wp, wp_vals, linestyle="-", marker="o", color=palette[0], label="WP")
        plt.xlabel("$S_w$")
        plt.ylabel("Relative permeability")
        plt.legend()
        plt.tight_layout()
        plt.savefig("relative_permeability.pdf", dpi=300)
        plt.show()


def main():
    params = _read_params()
    try:
        # Prefer 'simulation', fallback to common misspelling 'simualtion', then 'measurement'
        sim_val = params.get("simulation")
        if sim_val is None:
            sim_val = params.get("simualtion")
        if sim_val is None:
            sim_val = params.get("measurement", 1)
        measurement = int(sim_val)
    except Exception:
        measurement = 1

    if measurement == 1:
        print("simulation = 1: Running PMM to simulate capillary pressure curve for a drainage process ...")
        pmm.main()
    elif measurement == 2:
        print("simulation = 2: Running PFVS to compute absolute permeability ...")
        cfg = pfvs._parse_input_txt()
        file_path = cfg.get("filename", cfg.get("mat", ""))
        try:
            width_cfg = int(cfg.get("filesize_x")) if cfg.get("filesize_x", None) is not None else None
            height_cfg = int(cfg.get("filesize_y")) if cfg.get("filesize_y", None) is not None else None
            depth_cfg = int(cfg.get("filesize_z")) if cfg.get("filesize_z", None) is not None else None
        except Exception:
            width_cfg = height_cfg = depth_cfg = None

        log_lines = []
        log_lines.append("simulation = 2: Running PFVS to compute absolute permeability ...")
        log_lines.append("input parameters loaded from input.txt")
        log_lines.append("Input Parameters:")
        log_lines.append(f"Input file: {file_path}")
        if None not in (width_cfg, height_cfg, depth_cfg):
            log_lines.append(f"File size: {width_cfg} x {height_cfg} x {depth_cfg}")
        else:
            log_lines.append("File size: unknown")
        if cfg.get("resolution", None) is not None:
            try:
                log_lines.append(f"Image resolution: {float(cfg.get('resolution'))} micro meter")
            except Exception:
                pass
        log_lines.append("====================================")

        # Attempt load for porosity preview and also to feed PFVS
        dom = None
        try:
            dom = pfvs._load_any_volume(file_path, None, cfg).astype(np.uint8)
            log_lines.append("Image loaded successfully")
            pores = np.sum(dom == 0)
            solids = np.sum(dom == 1)
            denom = pores + solids
            porosity = (pores / denom) if denom > 0 else 0.0
            log_lines.append(f"Porous domain porosity: {porosity:.6f}")
            log_lines.append("=====================================")
        except Exception as e:
            log_lines.append(f"Image failed to load: {e}")
            log_lines.append("=====================================")

        # If not loaded already, PFVS will fail; but proceed if dom was loaded
        # Prepare PFVS parameters
        if cfg.get("resolution", None) is not None:
            voxel_size_m = float(cfg.get("resolution")) * 1e-6
        else:
            voxel_size_m = float(cfg.get("voxel", 1e-6))
        alpha = 1.0
        gradk = 0
        fdgpa = 1
        fdgpa_yd = 0
        micropore = 1 if str(cfg.get("micropore", 0)).strip().lower() in ("1", "true", "yes", "y", "on") else 0
        cond_flag = 1 if str(cfg.get("cond_flag", 1)).strip().lower() in ("1", "true", "yes", "y", "on") else 0
        pin = float(cfg.get("pin", 1.0))
        pout = float(cfg.get("pout", 0.0))

        if dom is not None:
            cond = (~dom.astype(bool)).astype(float) if cond_flag else None
            K, _, _, phi, phi_eff = solve_pfvs(
                dom,
                voxel_size_m,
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
            log_lines.append(f"Permeability (Darcy): {K[0]:.4f}")

        # Print to console (avoid repeating the initial header already printed above)
        for idx, line in enumerate(log_lines):
            if idx == 0:
                continue
            print(line)

        # Save to result.txt
        with open("result_absolute_permeability.txt", "w") as fp:
            for line in log_lines:
                fp.write(line + "\n")
    elif measurement == 3:
        print("simulation = 3: Running PMM then PFVS to compute relative permeability ...")
        # Print informative info before running PFVS
        cfg = pfvs._parse_input_txt()
        file_path = cfg.get("filename", cfg.get("mat", ""))
        try:
            width_cfg = int(cfg.get("filesize_x")) if cfg.get("filesize_x", None) is not None else None
            height_cfg = int(cfg.get("filesize_y")) if cfg.get("filesize_y", None) is not None else None
            depth_cfg = int(cfg.get("filesize_z")) if cfg.get("filesize_z", None) is not None else None
        except Exception:
            width_cfg = height_cfg = depth_cfg = None

        print("input parameters loaded from input.txt")
        print("Input Parameters:")
        print(f"Input file: {file_path}")
        if None not in (width_cfg, height_cfg, depth_cfg):
            print(f"File size: {width_cfg} x {height_cfg} x {depth_cfg}")
        else:
            print("File size: unknown")
        if cfg.get("resolution", None) is not None:
            try:
                print(f"Image resolution: {float(cfg.get('resolution'))} micro meter")
            except Exception:
                pass
        print("====================================")

        try:
            dom_preview = pfvs._load_any_volume(file_path, None, cfg).astype(np.uint8)
            print("Image loaded successfully")
            pores = np.sum(dom_preview == 0)
            solids = np.sum(dom_preview == 1)
            denom = pores + solids
            porosity = (pores / denom) if denom > 0 else 0.0
            print(f"Porous domain porosity: {porosity:.6f}")
            print("=====================================")
        except Exception as e:
            print(f"Image failed to load: {e}")
            print("=====================================")

        _run_pmm_and_filter_then_pfvs()
    elif measurement == 4:
        print("simulation = 4: Running PFVS on experimental images to compute relative permeability ...")
        # Use PFVS config
        cfg = pfvs._parse_input_txt()
        width = int(cfg.get("filesize_x"))
        height = int(cfg.get("filesize_y"))
        depth = int(cfg.get("filesize_z"))
        resolution = float(cfg.get("resolution"))

        # PFVS numeric params
        if cfg.get("resolution", None) is not None:
            voxel_size_m = float(cfg.get("resolution")) * 1e-6
        else:
            voxel_size_m = float(cfg.get("voxel", 1e-6))
        alpha = 1.0
        gradk = 0
        fdgpa = 1
        fdgpa_yd = 0
        micropore = 1 if str(cfg.get("micropore", 0)).strip().lower() in ("1", "true", "yes", "y", "on") else 0
        cond_flag = 1 if str(cfg.get("cond_flag", 1)).strip().lower() in ("1", "true", "yes", "y", "on") else 0
        pin = float(cfg.get("pin", 1.0))
        pout = float(cfg.get("pout", 0.0))

        # Parse experimental file list
        exp_str = cfg.get("exp_filename", "").strip()
        exp_files = []
        if exp_str:
            for token in exp_str.replace(",", " ").split():
                exp_files.append(os.path.abspath(token))

        if not exp_files:
            print("No experimental files provided in exp_filename; nothing to process.")
            return

        # Absolute permeability on FIRST experimental file after label transform: 1->0, then >0->1
        first_path = exp_files[0]
        print(f"Computing absolute permeability on porous domain: {os.path.basename(first_path)}")
        dom_abs_src = _load_saved_comb_raw_xyz(first_path, width, height, depth).astype(np.uint8)
        dom_abs = dom_abs_src.copy()
        dom_abs[dom_abs == 1] = 0
        dom_abs[dom_abs > 0] = 1
        cond_abs = (~dom_abs.astype(bool)).astype(float) if cond_flag else None
        K_abs, _, _, _, _ = solve_pfvs(
            dom_abs,
            voxel_size_m,
            alpha,
            gradk,
            fdgpa,
            fdgpa_yd,
            micropore,
            pin,
            pout,
            cond_flag,
            cond_abs,
            solver_tol=float(cfg.get("solver_tol", 1e-8)) if cfg.get("solver_tol", None) is not None else None,
            solver_dtype=str(cfg.get("solver_dtype", "float64")).lower() if cfg.get("solver_dtype", None) is not None else None,
        )
        abs_perm = float(K_abs[0])
        print(f"Absolute permeability (Darcy): {abs_perm:.6f}")

        # Prepare results file with informative header
        results_path = os.path.abspath("results_relative_permeability.txt")
        header_lines = []
        header_lines.append("simulation = 4: Running PFVS on experimental images to compute relative permeability ...")
        header_lines.append("input parameters loaded from input.txt")
        header_lines.append("Input Parameters:")
        header_lines.append("Experimental files:")
        for pth in exp_files:
            header_lines.append(f"  - {os.path.basename(pth)}")
        header_lines.append(f"File size: {width} x {height} x {depth}")
        header_lines.append(f"Image resolution: {resolution} micro meter")
        header_lines.append("=====================================")
        with open(results_path, "w") as fp:
            for line in header_lines:
                fp.write(line + "\n")
            fp.write("absolute_permeability\t{:.6f}\n".format(abs_perm))
            fp.write("S_w\tnwp_effective_perm\twp_effective_perm\tnwp_relative_perm\twp_relative_perm\n")

        for path in exp_files:
            # Load comb-like RAW preserving labels (0,1,2)
            domain_full_xyz = _load_saved_comb_raw_xyz(path, width, height, depth).astype(np.uint8)

            # Compute saturation from data (Sw = sum==1 / (sum==0 + sum==1))
            wp_voxels = int(np.sum(domain_full_xyz == 1))
            nwp_voxels = int(np.sum(domain_full_xyz == 0))
            denom = wp_voxels + nwp_voxels
            saturation = (wp_voxels / denom) if denom > 0 else 0.0
            print(f"Running PFVS on saturation {saturation:.4f} ...")

            # NWP effective perm
            dom_nwp = (domain_full_xyz > 0).astype(np.uint8)
            cond_nwp = (~dom_nwp.astype(bool)).astype(float) if cond_flag else None
            K_nwp, _, _, _, _ = solve_pfvs(
                dom_nwp,
                voxel_size_m,
                alpha,
                gradk,
                fdgpa,
                fdgpa_yd,
                micropore,
                pin,
                pout,
                cond_flag,
                cond_nwp,
                solver_tol=float(cfg.get("solver_tol", 1e-8)) if cfg.get("solver_tol", None) is not None else None,
                solver_dtype=str(cfg.get("solver_dtype", "float64")).lower() if cfg.get("solver_dtype", None) is not None else None,
            )
            nwp_eff = float(K_nwp[0])

            # WP effective perm: 0->3, 1->0, then >0->1
            dom_wp = domain_full_xyz.copy()
            dom_wp[dom_wp == 0] = 3
            dom_wp[dom_wp == 1] = 0
            dom_wp[dom_wp > 0] = 1
            dom_wp = dom_wp.astype(np.uint8)
            cond_wp = (~dom_wp.astype(bool)).astype(float) if cond_flag else None
            K_wp, _, _, _, _ = solve_pfvs(
                dom_wp,
                voxel_size_m,
                alpha,
                gradk,
                fdgpa,
                fdgpa_yd,
                micropore,
                pin,
                pout,
                cond_flag,
                cond_wp,
                solver_tol=float(cfg.get("solver_tol", 1e-8)) if cfg.get("solver_tol", None) is not None else None,
                solver_dtype=str(cfg.get("solver_dtype", "float64")).lower() if cfg.get("solver_dtype", None) is not None else None,
            )
            wp_eff = float(K_wp[0])

            # Relative permeabilities
            nwp_rel = (nwp_eff / abs_perm) if abs_perm != 0.0 else 0.0
            wp_rel = (wp_eff / abs_perm) if abs_perm != 0.0 else 0.0

            with open(results_path, "a") as fp:
                fp.write(f"{saturation:.4f}\t{nwp_eff:.6f}\t{wp_eff:.6f}\t{nwp_rel:.6f}\t{wp_rel:.6f}\n")
            print(f"  sat={saturation:.4f}  nwp_eff={nwp_eff:.6f}  wp_eff={wp_eff:.6f}  nwp_rel={nwp_rel:.6f}  wp_rel={wp_rel:.6f}")
            print("=====================================")
        # After loop: plot relative permeabilities vs saturation (filter out zeros)
        # Gather data back from file content we just wrote in this branch
        try:
            sats_all_4: list[float] = []
            nwp_rel_all_4: list[float] = []
            wp_rel_all_4: list[float] = []
            with open(results_path, "r") as fp:
                for line in fp:
                    if line.strip() and line[0].isdigit():
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            s_val = float(parts[0])
                            nwp_r = float(parts[3])
                            wp_r = float(parts[4])
                            sats_all_4.append(s_val)
                            nwp_rel_all_4.append(nwp_r)
                            wp_rel_all_4.append(wp_r)
            if sats_all_4:
                sns.set(style="white")
                palette = sns.color_palette("muted")
                sats_nwp = [s for s, r in zip(sats_all_4, nwp_rel_all_4) if r != 0.0]
                nwp_vals = [r for r in nwp_rel_all_4 if r != 0.0]
                sats_wp = [s for s, r in zip(sats_all_4, wp_rel_all_4) if r != 0.0]
                wp_vals = [r for r in wp_rel_all_4 if r != 0.0]

                plt.figure()
                if sats_nwp:
                    plt.plot(sats_nwp, nwp_vals, linestyle="-", marker="o", color=palette[1], label="NWP")
                if sats_wp:
                    plt.plot(sats_wp, wp_vals, linestyle="-", marker="o", color=palette[0], label="WP")
                plt.xlabel("$S_w$")
                plt.ylabel("Relative permeability")
                plt.legend()
                plt.tight_layout()
                plt.savefig("relative_permeability.pdf", dpi=300)
                plt.show()
        except Exception:
            pass
    else:
        raise ValueError("Unsupported measurement value. Use 1, 2, or 3.")


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        mp.set_start_method("spawn", force=True)
    main()


