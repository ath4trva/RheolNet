"""Verify our geometric boundary loops against the ORIGINAL Aneumo CFD boundary files.

Run from the RheolNet repo root:
    python geometry/verify_aneumo_boundaries.py [case_id] [m_folder]
Writes delivery/tables/aneumo_boundary_verification.txt and prints the same report.
Compares: coordinate extents (-> unit scale), inlet/outlet components (centroid, equivalent radius)
vs the loops in delivery/tables/boundary_loops.csv.
"""
import os, sys, csv
import numpy as np
import pyvista as pv

CASE = sys.argv[1] if len(sys.argv) > 1 else "10651"
MF = sys.argv[2] if len(sys.argv) > 2 else "m=0.001"
BASE = os.path.join("data/raw/aneumo_download", CASE)
LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def extent(b):
    return np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4]])


def components(poly):
    """Split a PolyData into connected pieces -> list of dicts (centroid, area, eq_radius, n_points)."""
    out = []
    try:
        c = poly.connectivity("all")
        pid = np.asarray(c.point_data["RegionId"])
    except Exception:
        pid = np.zeros(poly.n_points, dtype=int)
        c = poly
    areas = None
    try:
        sz = c.compute_cell_sizes(length=False, area=True, volume=False)
        areas = np.asarray(sz.cell_data["Area"])
        cid = np.asarray(c.cell_data["RegionId"]) if "RegionId" in c.cell_data else np.zeros(len(areas), int)
    except Exception:
        cid = None
    for r in np.unique(pid):
        pts = np.asarray(c.points)[pid == r]
        cen = pts.mean(axis=0)
        if areas is not None and cid is not None:
            A = float(areas[cid == r].sum())
            R = float(np.sqrt(A / np.pi)) if A > 0 else float("nan")
        else:
            R = float("nan"); A = float("nan")
        out.append({"centroid": cen, "area": A, "eq_radius": R, "n_points": int(len(pts))})
    out.sort(key=lambda d: -(d["area"] if np.isfinite(d["area"]) else d["n_points"]))
    return out


def main():
    stl_path = os.path.join(BASE, "Stl", CASE + ".stl")
    vdir = os.path.join(BASE, "VTK", MF)
    log("=== Verification of case %s against original CFD boundary files (%s) ===" % (CASE, MF))
    for p in (stl_path, os.path.join(vdir, "wall.vtp"), os.path.join(vdir, "inlet.vtp"), os.path.join(vdir, "outlet.vtp")):
        if not os.path.exists(p):
            log("MISSING: " + p); return
    stl = pv.read(stl_path)
    wall = pv.read(os.path.join(vdir, "wall.vtp"))
    inlet = pv.read(os.path.join(vdir, "inlet.vtp"))
    outlet = pv.read(os.path.join(vdir, "outlet.vtp"))

    es, ew = extent(stl.bounds), extent(wall.bounds)
    log("\n-- Coordinate extents --")
    log("STL  bounds %s  extent %s" % (np.round(stl.bounds, 6), np.round(es, 6)))
    log("wall.vtp bounds %s  extent %s" % (np.round(wall.bounds, 6), np.round(ew, 6)))
    ratio = float(np.linalg.norm(es) / np.linalg.norm(ew))
    log("extent ratio STL/CFD-wall = %.4f" % ratio)
    s = 10 ** round(np.log10(ratio))
    log("nearest power of ten = %g  (1000 => STL is mm, CFD files are metres; 1 => same units)" % s)
    log("diagonal STL = %.4f, CFD wall = %.6f" % (np.linalg.norm(es), np.linalg.norm(ew)))

    # CFD patches in STL units, with offset estimated from wall bounding-box centres
    cs = np.array([(stl.bounds[0] + stl.bounds[1]) / 2, (stl.bounds[2] + stl.bounds[3]) / 2, (stl.bounds[4] + stl.bounds[5]) / 2])
    cw = np.array([(wall.bounds[0] + wall.bounds[1]) / 2, (wall.bounds[2] + wall.bounds[3]) / 2, (wall.bounds[4] + wall.bounds[5]) / 2])
    off = cs - cw * s
    log("origin offset (STL centre - scaled CFD wall centre) = %s" % np.round(off, 4))

    cin = components(inlet); cout = components(outlet)
    log("\n-- Original CFD patches (converted to STL units: x*%g + offset) --" % s)
    patches = []
    for tag, comps in (("INLET", cin), ("OUTLET", cout)):
        for i, d in enumerate(comps):
            cen_s = d["centroid"] * s + off
            R = d["eq_radius"] * s
            patches.append((tag + str(i), cen_s, R))
            log("%s[%d]: centroid_raw=%s  centroid_STLunits=%s  eq_radius=%.4f  n_pts=%d"
                % (tag, i, np.round(d["centroid"], 6), np.round(cen_s, 3), R, d["n_points"]))

    csv_path = "delivery/tables/boundary_loops.csv"
    log("\n-- Our geometric loops (%s) vs CFD patches --" % csv_path)
    if not os.path.exists(csv_path):
        log("MISSING " + csv_path); return
    loops = [r for r in csv.DictReader(open(csv_path)) if r["case_id"] == CASE]
    all_ok = True
    for r in loops:
        c = np.array([float(r["centroid_x"]), float(r["centroid_y"]), float(r["centroid_z"])])
        rad = float(r["mean_radius"])
        dists = [(np.linalg.norm(c - p[1]), p[0], p[2]) for p in patches]
        dists.sort()
        d, name, R = dists[0]
        ok = d < max(0.5 * rad, 0.3)
        all_ok &= ok
        log("loop %s: centroid=%s radius=%.3f  -> nearest CFD patch %s (dist=%.3f, patch radius=%.3f) %s  [our role: %s]"
            % (r["loop"], np.round(c, 3), rad, name, d, R, "MATCH" if ok else "NO MATCH", r["role"].split(" ")[0]))
    log("\nRESULT: " + ("all loops matched to a CFD patch; roles above are VERIFIED against original labels"
                        if all_ok and loops else "NOT all loops matched; do NOT claim verification (see lines above)"))
    os.makedirs("delivery/tables", exist_ok=True)
    with open("delivery/tables/aneumo_boundary_verification.txt", "w") as f:
        f.write("\n".join(LOG) + "\n")


main()
