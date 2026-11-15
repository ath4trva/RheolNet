import numpy as np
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
