#!/usr/bin/env python3
"""
export_delivery.py  --  builds the Tasks 2.1-2.5 delivery package for RheolNet.

Place this file in  RheolNet/geometry/  and run from anywhere inside the
rheolnet-vmtk conda env (needs VMTK + pyvista + scipy; torch optional):

    conda activate rheolnet-vmtk
    python3 geometry/export_delivery.py

Output:  RheolNet/delivery/   and   RheolNet/RheolNet_Aditya_Tasks_2.1-2.5_delivery.zip
Every section is wrapped in try/except, so one failing case never kills the run;
all failures are written to delivery/RUN_REPORT.txt.
"""
import os
import sys
import csv
import json
import time
import shutil
import traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)

OUT = "delivery"
ANEUMO_DIR = "data/raw/aneumo"
ANEURISK_DIR = "data/raw/aneurisk_download/AneuRisk65"
VMR_CASES = [
    ("0070_H_CORO_KD", "data/raw/vmr_download/0070_H_CORO_KD/0070_H_CORO_KD/Meshes/0183_1002.vtp"),
    ("0240_H_AO_COA", "data/raw/vmr_download/0240_H_AO_COA/0240_H_AO_COA/Meshes/P014.vtp"),
    ("0137_H_CORO_KD", "data/raw/vmr_download/0137_H_CORO_KD/Meshes/mesh-complete/mesh-complete.exterior.vtp"),
]
N_ANEURISK_GEOMETRY = 5
SEED = 0
SAMPLING = dict(n_interior=20000, n_wall=5000, n_inlet=200, n_outlet=200, n_time=5, t_max=1.0)
UNITS = {
    "aneumo": "mm (ASSUMED - vessel diameters ~3 are consistent with mm; verify against Aneumo paper)",
    "vmr": "cm (ASSUMED - SimVascular convention; verify per model)",
    "aneurisk65": "mm (ASSUMED - per AneuRisk65 papers; verify)",
}

LOG = []


def log(msg=""):
    print(msg)
    LOG.append(str(msg))


def section(name):
    log("")
    log("=== " + name + " ===")


def write_csv(path, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def to_bool(v):
    if isinstance(v, str):
        return v.strip().lower() == "true"
    return bool(v)


# ---------------------------------------------------------------------------
# 0. Precision patches to the existing code (idempotent)
# ---------------------------------------------------------------------------
SAMPLER_SRC = '''import numpy as np
import pyvista as pv
import h5py


def _surface_for_inside_test(vg):
    """Returns (closed PolyData or None, note). Open vessel ends are capped
    with fill_holes() for the inside/outside test only."""
    if vg.faces is None or len(vg.faces) == 0:
        return None, "no surface mesh"
    n = len(vg.faces)
    faces = np.hstack([np.full((n, 1), 3), vg.faces]).astype(np.int64).ravel()
    surf = pv.PolyData(vg.points, faces)
    if surf.n_open_edges == 0:
        return surf, "closed surface"
    capped = surf.fill_holes(1e6)
    if capped.n_open_edges == 0:
        return capped, "open ends capped with fill_holes (test only)"
    return None, "surface not closed even after capping"


def inside_mask(vg, pts_xyz):
    """Boolean mask of points inside the vessel lumen, or (None, note) if the
    test is not valid for this geometry."""
    surf, note = _surface_for_inside_test(vg)
    if surf is None:
        return None, note
    cloud = pv.PolyData(np.asarray(pts_xyz, dtype=np.float64))
    sel = cloud.select_enclosed_points(surf, check_surface=False)
    return np.asarray(sel["SelectedPoints"]).astype(bool), note


def planar_caps(vg, min_faces=30, cos_tol=0.9995):
    """For CLOSED surfaces whose openings are sealed with flat cap faces: finds
    large connected planar patches (cap discs). Geometric detection only; the
    inlet/outlet ROLE is not decided here. Returns caps sorted by area (largest first)."""
    if vg.faces is None or len(vg.faces) == 0:
        return []
    n = len(vg.faces)
    faces = np.hstack([np.full((n, 1), 3), vg.faces]).astype(np.int64).ravel()
    surf = pv.PolyData(vg.points, faces).compute_normals(cell_normals=True, point_normals=False,
                                                         auto_orient_normals=False, consistent_normals=False)
    nrm = np.asarray(surf.cell_data["Normals"], dtype=np.float64)
    cen = np.asarray(surf.cell_centers().points, dtype=np.float64)
    area = np.asarray(surf.compute_cell_sizes(length=False, area=True, volume=False).cell_data["Area"])
    diag = float(np.linalg.norm(vg.bounds["max"] - vg.bounds["min"]))
    plane_tol = 5e-4 * diag
    keys = np.round(nrm * 50.0).astype(np.int64)            # ~1 degree bins
    uniq, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    taken = np.zeros(n, dtype=bool)
    caps = []
    for u in np.argsort(-cnt):
        if cnt[u] < min_faces:
            break
        seed = (inv.ravel() == u) & ~taken
        if seed.sum() < min_faces:
            continue
        n0 = nrm[seed].mean(axis=0); n0 /= np.linalg.norm(n0)
        c0 = np.median(cen[seed], axis=0)
        cand = (nrm @ n0 > cos_tol) & (np.abs((cen - c0) @ n0) < plane_tol) & ~taken
        if cand.sum() < min_faces:
            continue
        sub = surf.extract_cells(np.where(cand)[0]).connectivity("all")
        rid = np.asarray(sub.cell_data["RegionId"])
        orig = np.where(cand)[0]
        for r in np.unique(rid):
            ids = orig[rid == r]
            if len(ids) < min_faces:
                continue
            a = float(area[ids].sum())
            vids = np.unique(vg.faces[ids].ravel())
            pc = vg.points[vids] - vg.points[vids].mean(axis=0)
            ev = np.sort(np.linalg.eigvalsh(pc.T @ pc / len(pc)))[::-1]
            if ev[0] <= 0 or np.sqrt(max(ev[1], 0.0) / ev[0]) < 0.5:
                continue          # elongated planar strip of the wall, not a disc-like cap
            taken[ids] = True
            caps.append({"face_ids": ids, "vertex_ids": vids, "points": vg.points[vids],
                         "centroid": (cen[ids] * area[ids, None]).sum(0) / a,
                         "normal": n0, "area": a, "equivalent_radius": float(np.sqrt(a / np.pi)),
                         "n_faces": int(len(ids))})
    caps.sort(key=lambda d: -d["area"])
    return caps


def boundary_loops(vg):
    """Open-edge loops of the surface mesh = the real openings (inlet/outlet caps).
    Purely geometric: it finds WHERE the vessel is open, it does NOT say which
    opening is the inlet. Returns loops sorted by mean radius (largest first)."""
    if vg.faces is None or len(vg.faces) == 0:
        return []
    n = len(vg.faces)
    faces = np.hstack([np.full((n, 1), 3), vg.faces]).astype(np.int64).ravel()
    surf = pv.PolyData(vg.points, faces)
    edges = surf.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                       manifold_edges=False, non_manifold_edges=False)
    if edges.n_points == 0:
        return []
    conn = edges.connectivity("all")
    rid = np.asarray(conn.point_data["RegionId"])
    loops = []
    for r in np.unique(rid):
        p = np.asarray(conn.points)[rid == r].astype(np.float64)
        if len(p) < 6:
            continue
        c = p.mean(axis=0)
        _, _, vt = np.linalg.svd(p - c, full_matrices=False)
        nrm = vt[2]
        rad = float(np.linalg.norm(p - c, axis=1).mean())
        planar_dev = float(np.abs((p - c) @ nrm).max())
        loops.append({"points": p, "centroid": c, "normal": nrm, "mean_radius": rad,
                      "n_points": int(len(p)), "max_out_of_plane": planar_dev})
    loops.sort(key=lambda d: -d["mean_radius"])
    return loops


def sample_collocation_points(vessel_geometry, n_interior=50000, n_wall=10000,
                              n_inlet=500, n_outlet=500, n_time=10, t_max=1.0):
    """
    Samples interior, wall, inlet, outlet points from a VesselGeometry and
    replicates them across n_time normalised cardiac-cycle samples in [0, t_max].

    Interior points:
      * mesh geometries: Delaunay tetrahedra centres, then FILTERED to points
        verified inside the lumen (Delaunay tessellates the convex hull, so
        unfiltered centres can lie outside curved vessels).
      * point-cloud geometries (AneuRisk65 reconstruction): random points on
        the segment between each wall point and its nearest centreline point.
    Inlet/outlet are a HEURISTIC (lowest/highest wall points along the longest
    bounding-box axis), not true boundary labels.
    """
    points = vessel_geometry.points
    bounds_min = vessel_geometry.bounds["min"]
    bounds_max = vessel_geometry.bounds["max"]

    wall_idx = np.random.choice(len(points), min(n_wall, len(points)), replace=False)
    wall_pts = points[wall_idx]

    interior_filter = "none"
    inside_fraction = None
    if vessel_geometry.faces is not None and len(vessel_geometry.faces) > 0:
        mesh = pv.PolyData(points, np.hstack([
            np.full((len(vessel_geometry.faces), 1), 3), vessel_geometry.faces
        ]).astype(np.int64))
        volume = mesh.delaunay_3d()
        candidates = volume.extract_cells(np.arange(volume.n_cells)).cell_centers().points
        try:
            mask, note = inside_mask(vessel_geometry, candidates)
        except Exception as ex:
            mask, note = None, "inside test error: " + str(ex)
        if mask is not None and int(mask.sum()) >= 100:
            inside_fraction = float(mask.mean())
            interior_filter = "applied (%s); kept %d/%d candidates" % (note, int(mask.sum()), len(candidates))
            candidates = candidates[mask]
        else:
            interior_filter = "NOT applied (%s)" % note
    else:
        centreline = vessel_geometry.metadata.get("centreline")
        if centreline is None:
            raise ValueError("point-cloud geometry has no stored centreline - cannot sample interior")
        from scipy.spatial import cKDTree
        _, nearest = cKDTree(centreline).query(points)
        axis_pts = centreline[nearest]
        fracs = np.random.uniform(0.05, 0.95, size=(len(points), 1))
        candidates = points + (axis_pts - points) * fracs
        interior_filter = "wall-to-centreline interpolation (reconstructed geometry)"

    idx = np.random.choice(len(candidates), min(n_interior, len(candidates)),
                           replace=len(candidates) < n_interior)
    interior_pts = candidates[idx]

    extent = bounds_max - bounds_min
    flow_axis = int(np.argmax(extent))
    axis_sorted = np.argsort(wall_pts[:, flow_axis])
    inlet_pts = wall_pts[axis_sorted[:n_inlet]]
    outlet_pts = wall_pts[axis_sorted[-n_outlet:]]

    time_samples = np.linspace(0, t_max, n_time)

    def add_time(pts):
        return np.vstack([np.hstack([pts, np.full((len(pts), 1), t)]) for t in time_samples])

    caps = planar_caps(vessel_geometry)
    cap_vids = (np.unique(np.concatenate([c["vertex_ids"] for c in caps]))
                if caps else np.array([], dtype=np.int64))
    wall_free = wall_idx[~np.isin(wall_idx, cap_vids)]
    wall_ex = add_time(points[wall_free])

    return {
        "interior": add_time(interior_pts),
        "wall": add_time(wall_pts),
        "inlet": add_time(inlet_pts),
        "outlet": add_time(outlet_pts),
        "source": vessel_geometry.source,
        "case_id": vessel_geometry.case_id,
        "interior_filter": interior_filter,
        "interior_candidate_inside_fraction": inside_fraction,
        "flow_axis": flow_axis,
        "boundary_loops": boundary_loops(vessel_geometry),
        "boundary_caps": caps,
        "wall_excluding_openings": wall_ex,
    }


def save_collocation_to_hdf5(coll_dict, save_path):
    with h5py.File(save_path, "w") as f:
        for key in ["interior", "wall", "inlet", "outlet"]:
            f.create_dataset(key, data=coll_dict[key])
        f.attrs["source"] = coll_dict["source"]
        f.attrs["case_id"] = str(coll_dict["case_id"])
        f.attrs["columns"] = "x,y,z,t (t normalised to [0,1] over one cardiac cycle)"
        f.attrs["interior_filter"] = str(coll_dict.get("interior_filter", "none"))
        f.attrs["inlet_outlet_method"] = "DEPRECATED heuristic subsets of wall points (NOT true boundaries); use group boundary_loops"
        f.attrs["time_column"] = "normalised phase in [0,1] over one cardiac cycle; NOT seconds (no physical period stored)"
        f.attrs["coordinate_unit"] = "ASSUMED, unverified; see geometry_manifest.csv"
        f.create_dataset("wall_excluding_openings", data=coll_dict["wall_excluding_openings"])
        gc = f.create_group("boundary_caps")
        gc.attrs["note"] = ("Flat cap patches detected on a closed surface (planar, connected, >=30 faces). Geometric "
                            "detection only; inlet/outlet ROLE unassigned and not verified.")
        for i, C in enumerate(coll_dict.get("boundary_caps", [])):
            h = gc.create_group("cap_%d" % i)
            h.create_dataset("points", data=C["points"])
            h.attrs["centroid"] = C["centroid"]; h.attrs["normal"] = C["normal"]
            h.attrs["area"] = C["area"]; h.attrs["equivalent_radius"] = C["equivalent_radius"]
            h.attrs["n_faces"] = C["n_faces"]; h.attrs["role"] = "unassigned"
        g = f.create_group("boundary_loops")
        g.attrs["note"] = ("Open-edge loops of the surface mesh: geometric openings. Role (inlet/outlet) is "
                           "UNASSIGNED and must be confirmed against the CFD case before use.")
        for i, L in enumerate(coll_dict.get("boundary_loops", [])):
            h = g.create_group("loop_%d" % i)
            h.create_dataset("points", data=L["points"])
            h.attrs["centroid"] = L["centroid"]
            h.attrs["normal"] = L["normal"]
            h.attrs["mean_radius"] = L["mean_radius"]
            h.attrs["n_points"] = L["n_points"]
            h.attrs["role"] = "unassigned"
    print("Saved collocation set to " + save_path)
'''


def patch_file(path, old, new, marker, label):
    with open(path) as f:
        s = f.read()
    if marker in s:
        log("  patch already applied: " + label)
        return
    if old not in s:
        log("  WARNING patch anchor not found (skipped): " + label)
        return
    with open(path, "w") as f:
        f.write(s.replace(old, new, 1))
    log("  PATCHED: " + label)


def apply_patches():
    section("0. Precision patches (idempotent)")
    # (a) sampler: inside-lumen filtering + correct point-cloud interior + attrs
    sp = os.path.join(HERE, "collocation_sampler.py")
    with open(sp, "w") as f:
        f.write(SAMPLER_SRC)
    log("  REWROTE: collocation_sampler.py (inside-lumen filter, correct AneuRisk interior, metadata attrs)")
    # (b) loader: keep AneuRisk centreline for correct interior sampling
    patch_file(os.path.join(HERE, "loader.py"),
               '"n_centreline_pts": n_pts,',
               '"n_centreline_pts": n_pts,\n            "centreline": centreline,',
               '"centreline": centreline', "loader.py: store AneuRisk centreline in metadata")
    # (c) ellipticity: use the two in-plane eigenvalues, not smallest (~0) one
    patch_file(os.path.join(HERE, "morphology.py"),
               "return 1.0 - (eigvals[-1] / eigvals[0])",
               "return 1.0 - (eigvals[1] / eigvals[0])",
               "eigvals[1] / eigvals[0]", "morphology.py: ellipticity uses in-plane eigenvalues")
    # (d) reliability flag must be a real bool, not numpy bool -> "False" string
    patch_file(os.path.join(HERE, "build_labelled_dataset.py"),
               "is_plausible = (ar is None) or (0 < ar <= 5)",
               "is_plausible = bool((ar is None) or (0 < ar <= 5))",
               "bool((ar is None)", "build_labelled_dataset.py: reliability flag as real bool")


def inside_fraction_of(vg, coll):
    """Independent re-check of interior points actually returned."""
    try:
        from collocation_sampler import inside_mask
        inter = coll["interior"]
        xyz = inter[inter[:, 3] == inter[0, 3]][:, :3]
        mask, note = inside_mask(vg, xyz)
        if mask is None:
            return None, note
        return float(mask.mean()), note
    except Exception as ex:
        return None, "inside test failed: " + str(ex)


def save_preview(vg, coll, path):
    try:
        import pyvista as pv
        pl = pv.Plotter(off_screen=True, window_size=(900, 700))
        for key, color in (("interior", "blue"), ("wall", "red"), ("inlet", "green"), ("outlet", "orange")):
            a = coll[key]
            a = a[a[:, 3] == a[0, 3]][:, :3]
            pl.add_points(pv.PolyData(a), color=color, point_size=2)
        pl.add_text("%s  %s   blue=interior red=wall green=inlet orange=outlet" % (vg.source, vg.case_id), font_size=8)
        pl.screenshot(path)
        pl.close()
        return True
    except Exception as ex:
        log("    preview failed: " + str(ex))
        return False


DOC_README = """# RheolNet - Person 2 delivery (Tasks 2.1 - 2.5)
Owner: Aditya Nivas Patil (1023216)   Branch: Aditya_data_pipeline

## Contents
| Folder / file | Task | What it is |
|---|---|---|
| geometry_files/ | 2.1 | Actual geometry inputs (Aneumo STL, VMR VTP, AneuRisk65 centreline TXT + Patients.txt) |
| tables/geometry_manifest.csv | 2.1 | Per-case: case_id, source, file, #points, #triangles, bounds, units, normals, boundary-label status |
| code/ | 2.1-2.5 | The exact Python code used (loader, sampler, dataset, morphology, labels) |
| collocation_h5/ | 2.2 | One HDF5 per case with datasets interior, wall, inlet, outlet (columns x,y,z,t) |
| previews/ | 2.2 | PNG visual check per case (blue interior, red wall, green inlet, orange outlet) |
| tables/collocation_qc.csv | 2.2 | Point counts, finite check, time range, interior-inside-lumen fraction |
| geometry_to_hdf5_map.json | 2.3 | case_id -> geometry file -> HDF5 file (paths relative to this folder) |
| dataset_example.py, tables/dataset_check.txt | 2.3 | Working VesselFlowDataset loading example + its output |
| tables/morphology_aneumo_vmtk.csv | 2.4 | Case-wise features for Aneumo (VMTK method) with QC columns |
| tables/morphology_aneurisk65_pca.csv | 2.4 | Case-wise features for AneuRisk65 (PCA-slicing method) with QC columns |
| docs/FEATURE_DEFINITIONS.md | 2.4 | Definition + unit of every feature |
| tables/aneurisk65_matched_ids.csv | 2.5 | patient index <-> code <-> geometry file <-> in feature matrix |
| tables/aneurisk65_feature_matrix.csv, tables/aneurisk65_label_vector.csv | 2.5 | Feature matrix X and label vector y (same row order, key = code) |
| docs/LABEL_DEFINITIONS.md | 2.5 | What the labels mean and where they come from |
| docs/KNOWN_LIMITATIONS.md | all | Honest list of what is approximate or unverified |
| RUN_REPORT.txt | all | Full log of this export run, including any failed cases |

## Coordinate units
"""

DOC_FEATURES = """# Feature definitions (Task 2.4)
Lengths are in the geometry's native unit (see README; mm assumed for Aneumo and AneuRisk65). Ratios are dimensionless.

| Feature | Definition | Unit |
|---|---|---|
| parent_vessel_diameter | VMTK: median centreline diameter (2 x max-inscribed-sphere radius) of the NON-sac part (two-pass baseline). PCA: median slice diameter over all slices. | length |
| has_detected_sac | True if any surface region bulges beyond 1.4 x local radius (VMTK) / 1.5 x parent diameter (PCA) | bool |
| neck_width | Diameter where the vessel returns to baseline calibre proximal to the sac (walk-back; tolerance 1.1 VMTK, 1.15 PCA) | length |
| sac_height | Distance from the neck centreline point to the dome. VMTK: dome = 98th-percentile surface bulge point (robust to a single bad vertex). PCA: widest sac slice. | length |
| max_sac_diameter | VMTK: 2 x 98th percentile of surface-to-centreline distance in the bulge region. PCA: widest sac slice diameter. | length |
| aspect_ratio (AR) | sac_height / neck_width | - |
| size_ratio (SR) | max_sac_diameter / parent_vessel_diameter | - |
| bottleneck_factor | max_sac_diameter / neck_width | - |
| undulation_index | centreline path length / straight end-to-end distance (PCA only) | - |
| mean_ellipticity | mean over slices of 1 - (lambda2 / lambda1) of in-plane covariance; 0 = circular (PCA only) | - |
| nonsphericity_index | 1 - (36*pi)^(1/3) V^(2/3) / A of the convex hull of the sac region; 0 = sphere (PCA only) | - |
| curvature_mean / curvature_max | discrete curvature of the centreline, |r' x r''| / |r'|^3 (PCA only) | 1/length |

## Quality-check columns
* aspect_ratio_plausible: 0 < AR <= 5 (clinically reported intracranial AR rarely exceeds ~5)
* neck_below_parent: neck_width < parent_vessel_diameter (an anatomical neck should not be wider than the parent vessel)
* neck_dependent_features_reliable (AneuRisk65): False when AR > 5; neck_width, sac_height, AR, SR and bottleneck_factor are then UNRELIABLE for that case (other features unaffected).
"""

DOC_LABELS = """# Label definitions (Task 2.5)

## What is in the label vector
`label_upper_location` (1/0) derived from AneuRisk65 `Patients.txt`, column `type`:
* U (Upper): aneurysm at/after the terminal bifurcation of the internal carotid artery -> 1
* L (Lower): aneurysm on the ICA before the terminal bifurcation -> 0
* N: no aneurysm (control) -> excluded from the feature matrix (nothing to measure)

## IMPORTANT: these are NOT rupture labels
AneuRisk65 records aneurysm LOCATION, not whether the aneurysm ruptured. Training a rupture classifier on
`label_upper_location` would be training on the wrong target. It is stored with
`label_type = location_risk_proxy` so it cannot be mistaken for rupture ground truth.

## Real rupture labels
CADA (cada.grand-challenge.org) provides rupture state per aneurysm (SAH criterion on CT/MRI; ~58% not ruptured / 42% ruptured).
Registration submitted; access pending. Once granted, CADA labels will be matched to CADA aneurysm geometry
(CADA ships STL meshes), so the VMTK morphology extractor can be used on them.

## Matching
Patients.txt row index == Rawdata_FKS_<index>.txt. See tables/aneurisk65_matched_ids.csv.
"""


def build_limitations(n_unreliable, ids_note):
    return """# Known limitations (read before using any number)

1. Units are ASSUMED (see README); not yet confirmed from each dataset's documentation.
2. Boundary labels: the legacy inlet/outlet datasets are a HEURISTIC (lowest/highest wall points along the longest
   bounding-box axis) and are SUBSETS OF THE WALL, so they overlap it by construction. Real openings are the open-edge
   loops (HDF5 group boundary_loops) or flat cap patches (group boundary_caps), listed in tables/boundary_loops.csv; their ROLE (inlet vs outlet) is unassigned
   and not verified. VMR ships real cap/inflow surfaces (not yet used).
3. Interior sampling: mesh interior points are Delaunay tetra centres filtered to the verified-inside set (fraction
   reported per case in collocation_qc.csv). If a surface could not be closed for the test, the filter was NOT applied
   and this is stated per case.
4. AneuRisk65 geometry is a RECONSTRUCTION (circular cross-section swept along the smoothed centreline with the raw,
   unsmoothed MISR radius). It is not a scanned surface; metadata flags it as approximated.
5. AneuRisk65 morphology uses PCA slicing, which can fail at neck detection: %d cases are flagged unreliable for
   neck-dependent features. Aneumo morphology uses VMTK (surface-to-centreline bulge distance).
6. VMR morphology was NOT computed (multi-branch coronary/aortic trees; extractor not validated for them).
7. Labels are location-based, not rupture (see LABEL_DEFINITIONS.md). CADA pending.
8. Aneumo CFD fields are Newtonian and intentionally NOT attached to the dataset (geometry only); non-Newtonian
   supervision will come from the OpenFOAM runs.
9. Time column t is normalised to [0,1] over one cardiac cycle (not seconds).
%s
""" % (n_unreliable, ids_note)


DATASET_EXAMPLE = '''"""Loading example for VesselFlowDataset. Run from this folder:  python3 dataset_example.py
Requires: numpy, h5py, pyvista, vtk, torch."""
import os, sys, json, h5py
BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE, "code"))
from loader import load_aneumo_as_vessel_geometry
from vessel_flow_dataset import VesselFlowDataset


def load_h5(path):
    with h5py.File(path, "r") as f:
        d = {k: f[k][:] for k in ("interior", "wall", "inlet", "outlet")}
        d["source"] = f.attrs["source"]
        d["case_id"] = f.attrs["case_id"]
    return d


mapping = json.load(open(os.path.join(BASE, "geometry_to_hdf5_map.json")))
geoms, colls = [], []
for e in mapping:
    if e["source"] != "aneumo":      # same pattern works for vmr / aneurisk65 with their loaders
        continue
    geoms.append(load_aneumo_as_vessel_geometry(os.path.join(BASE, e["geometry_file"]), case_id=e["case_id"]))
    colls.append(load_h5(os.path.join(BASE, e["hdf5_file"])))

ds = VesselFlowDataset(geoms, colls)          # cfd_data=None -> geometry-only (no CFD supervision)
print("n geometries:", len(ds))
item = ds.sample_geometry(0)
print("case:", item["case_id"], "interior tensor:", tuple(item["interior"].shape))   # (N, 4): x,y,z,t
batch = ds.get_batch(batch_size=4)
print("batch size:", len(batch), [b["case_id"] for b in batch])
'''


def main():
    t_start = time.time()
    for d in ("geometry_files/aneumo", "geometry_files/vmr", "geometry_files/aneurisk65",
              "collocation_h5", "previews", "tables", "docs", "code"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)

    apply_patches()

    from loader import (load_aneumo_as_vessel_geometry, load_vmr_as_vessel_geometry,
                        load_aneurisk_as_vessel_geometry)
    from labels import load_aneurisk_location_risk
    from collocation_sampler import sample_collocation_points, save_collocation_to_hdf5

    # ------------------------------------------------------------------ 2.1
    section("2.1 Geometry loader")
    entries = []

    def try_load(source, case_id, path, fn):
        try:
            vg = fn(path, case_id=case_id)
            entries.append({"vg": vg, "path": path, "source": source, "case_id": case_id})
            log("  OK   %-10s %-18s %8d points" % (source, case_id, vg.n_points()))
        except Exception as ex:
            log("  FAIL %-10s %-18s %s" % (source, case_id, ex))

    if os.path.isdir(ANEUMO_DIR):
        for fn_ in sorted(os.listdir(ANEUMO_DIR)):
            if fn_.endswith(".stl"):
                try_load("aneumo", fn_[:-4], os.path.join(ANEUMO_DIR, fn_), load_aneumo_as_vessel_geometry)
    for cid, p in VMR_CASES:
        try_load("vmr", cid, p, load_vmr_as_vessel_geometry)
    patients = []
    try:
        patients = load_aneurisk_location_risk(ANEURISK_DIR + "/Patients.txt")
        for pr in patients[:N_ANEURISK_GEOMETRY]:
            p = "%s/Rawdata_FKS_%d.txt" % (ANEURISK_DIR, pr["patient_index"])
            try_load("aneurisk65", pr["code"], p, load_aneurisk_as_vessel_geometry)
    except Exception as ex:
        log("  FAIL AneuRisk65 Patients.txt: " + str(ex))

    manifest = []
    for e in entries:
        vg = e["vg"]
        dst_dir = os.path.join(OUT, "geometry_files", vg.source)
        shutil.copy(e["path"], dst_dir)
        e["package_file"] = "geometry_files/%s/%s" % (vg.source, os.path.basename(e["path"]))
        faces = vg.faces
        manifest.append({
            "case_id": vg.case_id, "source": vg.source, "geometry_file": e["package_file"],
            "n_points": vg.n_points(), "n_triangles": 0 if faces is None else len(faces),
            "bounds_min_x": vg.bounds["min"][0], "bounds_min_y": vg.bounds["min"][1], "bounds_min_z": vg.bounds["min"][2],
            "bounds_max_x": vg.bounds["max"][0], "bounds_max_y": vg.bounds["max"][1], "bounds_max_z": vg.bounds["max"][2],
            "coordinate_unit": UNITS[vg.source],
            "has_point_normals": vg.normals is not None,
            "is_reconstructed_not_scanned": vg.is_approximated(),
            "boundary_labels": "geometric open-edge loops in boundary_loops.csv (role unassigned); legacy inlet/outlet sets are heuristic wall subsets",
        })
    write_csv(os.path.join(OUT, "tables/geometry_manifest.csv"), manifest)
    if os.path.exists(ANEURISK_DIR + "/Patients.txt"):
        shutil.copy(ANEURISK_DIR + "/Patients.txt", os.path.join(OUT, "geometry_files/aneurisk65"))
    for fn_ in sorted(os.listdir(HERE)):
        if fn_.endswith(".py") and fn_ != "export_delivery.py":
            shutil.copy(os.path.join(HERE, fn_), os.path.join(OUT, "code"))
    log("  loaded %d geometries" % len(entries))

    # ------------------------------------------------------------------ 2.2
    section("2.2 Collocation sampler")
    qc_rows, mapping, loop_rows = [], [], []
    for e in entries:
        vg = e["vg"]
        key = "%s_%s" % (vg.source, vg.case_id)
        try:
            np.random.seed(SEED)
            t0 = time.time()
            coll = sample_collocation_points(vg, **SAMPLING)
            h5 = "collocation_h5/%s.h5" % key
            save_collocation_to_hdf5(coll, os.path.join(OUT, h5))
            e["coll"] = coll
            import h5py as _h
            with _h.File(os.path.join(OUT, h5), "r") as _f:
                if "boundary_loops" not in _f and "boundary_caps" not in _f and vg.source == "aneumo":
                    raise RuntimeError("saved HDF5 has no boundary_loops/boundary_caps (stale code?)")
            frac, note = inside_fraction_of(vg, coll)
            png = "previews/%s.png" % key
            save_preview(vg, coll, os.path.join(OUT, png))
            row = {"case_id": vg.case_id, "source": vg.source, "hdf5_file": h5, "preview": png,
                   "seed": SEED, "sampling_seconds": round(time.time() - t0, 1),
                   "t_min": float(coll["wall"][:, 3].min()), "t_max": float(coll["wall"][:, 3].max()),
                   "n_time_samples": len(np.unique(coll["wall"][:, 3])),
                   "interior_inside_fraction": frac, "inside_test_note": note,
                   "interior_filter": coll["interior_filter"]}
            for k in ("interior", "wall", "inlet", "outlet"):
                row["n_" + k] = len(coll[k])
                row[k + "_all_finite"] = bool(np.isfinite(coll[k]).all())
            row["n_open_loops"] = len(coll["boundary_loops"]); row["n_planar_caps"] = len(coll["boundary_caps"])
            qc_rows.append(row)
            for i, C in enumerate(coll["boundary_caps"]):
                loop_rows.append({"case_id": vg.case_id, "source": vg.source, "kind": "planar_cap", "loop": i,
                                  "centroid_x": C["centroid"][0], "centroid_y": C["centroid"][1], "centroid_z": C["centroid"][2],
                                  "normal_x": C["normal"][0], "normal_y": C["normal"][1], "normal_z": C["normal"][2],
                                  "mean_radius": C["equivalent_radius"], "n_points": C["n_faces"],
                                  "max_out_of_plane": 0.0,
                                  "role": ("inlet_by_Aneumo_rule (largest opening; UNVERIFIED vs CFD patch names)" if (vg.source == "aneumo" and i == 0) else "outlet_by_Aneumo_rule (UNVERIFIED vs CFD patch names)" if vg.source == "aneumo" else "unassigned (flat cap; not verified as inlet/outlet)")})
            for i, L in enumerate(coll["boundary_loops"]):
                loop_rows.append({"case_id": vg.case_id, "source": vg.source, "kind": "open_edge_loop", "loop": i,
                                  "centroid_x": L["centroid"][0], "centroid_y": L["centroid"][1], "centroid_z": L["centroid"][2],
                                  "normal_x": L["normal"][0], "normal_y": L["normal"][1], "normal_z": L["normal"][2],
                                  "mean_radius": L["mean_radius"], "n_points": L["n_points"],
                                  "max_out_of_plane": L["max_out_of_plane"],
                                  "role": ("inlet_by_Aneumo_rule (largest opening; UNVERIFIED vs CFD patch names)" if (vg.source == "aneumo" and i == 0) else "outlet_by_Aneumo_rule (UNVERIFIED vs CFD patch names)" if vg.source == "aneumo" else "unassigned (geometric opening; not verified as inlet/outlet)")})
            mapping.append({"case_id": vg.case_id, "source": vg.source,
                            "geometry_file": e["package_file"], "hdf5_file": h5})
            log("  OK   %-28s inside=%s  (%s)" % (key, "n/a" if frac is None else "%.3f" % frac, note))
        except Exception as ex:
            log("  FAIL %-28s %s" % (key, ex))
            log(traceback.format_exc())
    write_csv(os.path.join(OUT, "tables/collocation_qc.csv"), qc_rows)
    write_csv(os.path.join(OUT, "tables/boundary_loops.csv"), loop_rows)
    with open(os.path.join(OUT, "geometry_to_hdf5_map.json"), "w") as f:
        json.dump(mapping, f, indent=2)

    # ------------------------------------------------------------------ 2.3
    section("2.3 VesselFlowDataset")
    with open(os.path.join(OUT, "dataset_example.py"), "w") as f:
        f.write(DATASET_EXAMPLE)
    try:
        import torch  # noqa: F401
        from vessel_flow_dataset import VesselFlowDataset
        ok = [e for e in entries if "coll" in e]
        ds = VesselFlowDataset([e["vg"] for e in ok], [e["coll"] for e in ok])
        lines = ["VesselFlowDataset check", "n geometries: %d" % len(ds)]
        item = ds.sample_geometry(0)
        for k in ("interior", "wall", "inlet", "outlet"):
            lines.append("sample_geometry(0)[%s].shape = %s" % (k, tuple(item[k].shape)))
        batch = ds.get_batch(batch_size=4)
        lines.append("get_batch(4) -> %d items, case_ids %s" % (len(batch), [b["case_id"] for b in batch]))
        lines.append("cfd supervision attached: no (cfd_data=None; geometry-only by design)")
        with open(os.path.join(OUT, "tables/dataset_check.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        log("  OK   " + "; ".join(lines[1:2] + lines[-2:-1]))
    except ImportError:
        log("  SKIPPED: torch not installed in this env.  Run:  pip install torch   then re-run this script.")
    except Exception as ex:
        log("  FAIL dataset check: %s" % ex)
        log(traceback.format_exc())

    # ------------------------------------------------------------------ 2.4
    section("2.4 Morphology (Aneumo via VMTK)")
    aneumo_rows = []
    try:
        from morphology_vmtk import VMTKMorphologyExtractor
        for e in entries:
            if e["source"] != "aneumo":
                continue
            try:
                f = VMTKMorphologyExtractor(e["vg"]).extract_all()
                ar, neck, par = f.get("aspect_ratio"), f.get("neck_width"), f.get("parent_vessel_diameter")
                f["aspect_ratio_plausible"] = None if ar is None else bool(0 < ar <= 5)
                f["neck_below_parent"] = None if (neck is None or par is None) else bool(neck < par)
                aneumo_rows.append(f)
                log("  OK   %-8s AR=%s neck=%s parent=%.3f" % (
                    e["case_id"], None if ar is None else round(float(ar), 3),
                    None if neck is None else round(float(neck), 3), float(par)))
            except Exception as ex:
                log("  FAIL %-8s %s" % (e["case_id"], ex))
    except Exception as ex:
        log("  FAIL importing VMTK extractor (are you in the rheolnet-vmtk env?): %s" % ex)
    write_csv(os.path.join(OUT, "tables/morphology_aneumo_vmtk.csv"), aneumo_rows)

    section("2.4/2.5 AneuRisk65 morphology + labels (PCA slicing)")
    ane_records = []
    try:
        from build_labelled_dataset import build_aneurisk_labelled_dataset
        ane_records, skipped = build_aneurisk_labelled_dataset(ANEURISK_DIR)
        log("  built %d records, skipped %d" % (len(ane_records), len(skipped)))
    except Exception as ex:
        log("  FAIL AneuRisk65 dataset build: %s" % ex)
        log(traceback.format_exc())

    code_to_idx = {p["code"]: p["patient_index"] for p in patients}
    for r in ane_records:
        r["neck_dependent_features_reliable"] = to_bool(r.get("neck_dependent_features_reliable", True))
        r["patient_index"] = code_to_idx.get(r["code"])
        r["geometry_file"] = "Rawdata_FKS_%s.txt" % r["patient_index"]
    n_unreliable = sum(1 for r in ane_records if not r["neck_dependent_features_reliable"])
    write_csv(os.path.join(OUT, "tables/morphology_aneurisk65_pca.csv"), ane_records)

    FEATURES = ["parent_vessel_diameter", "sac_height", "neck_width", "max_sac_diameter", "aspect_ratio",
                "size_ratio", "bottleneck_factor", "undulation_index", "mean_ellipticity",
                "nonsphericity_index", "curvature_mean", "curvature_max"]
    X_rows, y_rows, in_matrix = [], [], set()
    for r in ane_records:
        row = {"code": r["code"], "patient_index": r["patient_index"]}
        for k in FEATURES:
            row[k] = r.get(k)
        row["neck_dependent_features_reliable"] = r["neck_dependent_features_reliable"]
        X_rows.append(row)
        y_rows.append({"code": r["code"], "patient_index": r["patient_index"],
                       "location_group": r["location_group"],
                       "label_upper_location": 1 if r["location_group"] == "U" else 0,
                       "label_type": "location_risk_proxy_NOT_rupture",
                       "label_source": "AneuRisk65 Patients.txt (type column)"})
        in_matrix.add(r["code"])
    write_csv(os.path.join(OUT, "tables/aneurisk65_feature_matrix.csv"), X_rows)
    write_csv(os.path.join(OUT, "tables/aneurisk65_label_vector.csv"), y_rows)
    matched = [{"patient_index": p["patient_index"], "code": p["code"], "location_group": p["location_group"],
                "geometry_file": "Rawdata_FKS_%d.txt" % p["patient_index"],
                "has_aneurysm": p["has_aneurysm"], "in_feature_matrix": p["code"] in in_matrix}
               for p in patients]
    write_csv(os.path.join(OUT, "tables/aneurisk65_matched_ids.csv"), matched)
    n_u = sum(1 for y in y_rows if y["label_upper_location"] == 1)
    log("  label balance: Upper(1)=%d  Lower(0)=%d  total=%d" % (n_u, len(y_rows) - n_u, len(y_rows)))
    log("  neck-dependent features UNRELIABLE in %d/%d cases (flagged)" % (n_unreliable, len(ane_records)))

    # ------------------------------------------------------------------ docs
    section("Docs + zip")
    unit_lines = "\n".join("* %s: %s" % (k, v) for k, v in UNITS.items())
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write(DOC_README + unit_lines + "\n")
    with open(os.path.join(OUT, "docs/FEATURE_DEFINITIONS.md"), "w") as f:
        f.write(DOC_FEATURES)
    with open(os.path.join(OUT, "docs/LABEL_DEFINITIONS.md"), "w") as f:
        f.write(DOC_LABELS)
    failed = [l for l in LOG if l.strip().startswith("FAIL")]
    note = "10. Failed items in this run: %d (see RUN_REPORT.txt)." % len(failed)
    with open(os.path.join(OUT, "docs/KNOWN_LIMITATIONS.md"), "w") as f:
        f.write(build_limitations(n_unreliable, note))
    log("  total run time: %.0f s" % (time.time() - t_start))
    with open(os.path.join(OUT, "RUN_REPORT.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    zip_path = shutil.make_archive("RheolNet_Aditya_Tasks_2.1-2.5_delivery", "zip", OUT)
    log("  ZIP: %s  (%.1f MB)" % (zip_path, os.path.getsize(zip_path) / 1e6))
    log("")
    log("DONE. Upload the zip to Google Drive and share the link. Check RUN_REPORT.txt for any FAIL lines.")


if __name__ == "__main__":
    main()
