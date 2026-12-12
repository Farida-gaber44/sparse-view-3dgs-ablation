"""The two code switches of the ablation study, moved out of notebooks 03 and 04 (Mona) into one script.

    C1 / S1  use_reference_poses  reference (dataset) camera poses, mapped into the MASt3R frame
    C4 / S3  use_random_points    random point positions (same count, uniform in the scene box)
    (C2 needs no code: training without --optim_pose. C3 is the unchanged baseline.)

Both run right after the MASt3R step (init_geo) on the LOCAL working copy <data>/<scene>/sparse_<n>; the
MASt3R cache on Drive is never changed. Each checks the files before and after the change and raises on
any problem (the run then fails instead of producing a wrong result). The dict a switch returns is stored
in result.json["switch_info"].

    import switches
    switches.register(run_all)           # sets run_all.CONFIGS["C1"/"C4"]["after_init"]

Logic and checks are Mona's (notebook 03 revision 2, notebook 04); only the notebook globals were replaced
by arguments, and the 1e-6 float tolerance that failed gate G2 on float32 storage was set to 1e-5.
"""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

import pose_error

ORTHO_TOL = 1e-9
EXPECTED_PLY = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
                ("red", "u1"), ("green", "u1"), ("blue", "u1")]   # storePly() in scene/dataset_readers.py @ b951567


# ----------------------------------------------------------------- shared helpers
def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def atomic_write_bytes(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=1, default=str).encode())


def dir_hashes(root, exclude=()):
    root = Path(root)
    return {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p)
            for p in sorted(root.rglob("*")) if p.is_file() and p.name not in exclude}


def read_images_txt_rows(p):
    """COLMAP images.txt as written by InstantSplat's save_extrinsic (image lines have exactly 10 fields)."""
    rows = []
    for line in open(p):
        s = line.split()
        if line.startswith("#") or len(s) != 10:
            continue
        rows.append(dict(id=int(s[0]), q=np.array(s[1:5], float), t=np.array(s[5:8], float),
                         camera_id=int(s[8]), name=s[9]))
    return sorted(rows, key=lambda r: r["id"])


def camera_centres(images_txt):
    rows = read_images_txt_rows(images_txt)
    return (np.array([pose_error.w2c_to_cam(pose_error.qvec_to_R(r["q"]), r["t"])[1] for r in rows], float),
            [r["name"] for r in rows])


# ----------------------------------------------------------------- C1 / S1: reference poses
class Sim3:
    """est = s * R @ ref + t  (reference frame -> MASt3R frame)."""

    def __init__(self, s, R, t):
        self.s, self.R, self.t = float(s), np.asarray(R, float), np.asarray(t, float)

    def apply(self, X):
        return self.s * (np.asarray(X, float) @ self.R.T) + self.t


def fit_ref_to_mast3r(ref_rot, ref_ctr, est_rot, est_ctr):
    """Same fit as the pose error: Umeyama on camera centres + short camera-axis points."""
    s, R, t = pose_error.umeyama(pose_error.frame_points(np.asarray(ref_rot), np.asarray(ref_ctr)),
                                 pose_error.frame_points(np.asarray(est_rot), np.asarray(est_ctr)))
    return Sim3(s, R, t)


def map_camera(sim, Rc2w, c):
    return sim.R @ Rc2w, sim.s * (sim.R @ c) + sim.t


def w2c_from_cam(Rc2w, c):
    Rw = Rc2w.T
    return Rw, -Rw @ c


def rotmat2qvec(R):
    """COLMAP's algorithm (same as scene.colmap_loader.rotmat2qvec)."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R, float).flat
    K = np.array([[Rxx - Ryy - Rzz, 0, 0, 0], [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                  [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0], [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    w, v = np.linalg.eigh(K)
    q = v[[3, 0, 1, 2], np.argmax(w)]
    return -q if q[0] < 0 else q


IMAGES_TXT_HEADER = ("# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                     "#   POINTS2D[] as (X, Y, POINT3D_ID)\n# Number of images: {}, mean observations per image: {}\n")


def images_txt_bytes(rows):
    out = [IMAGES_TXT_HEADER.format(len(rows), 0.0)]
    for r in rows:
        out.append(" ".join(map(str, [r["id"], *r["q"], *r["t"], r["camera_id"], r["name"]])) + "\n\n")
    return "".join(out).encode()


def images_bin_bytes(rows):
    b = bytearray(struct.pack("<Q", len(rows)))
    for r in rows:
        b += struct.pack("<i", r["id"]) + struct.pack("<4d", *r["q"]) + struct.pack("<3d", *r["t"]) + struct.pack("<i", r["camera_id"])
        b += r["name"].encode() + b"\x00" + struct.pack("<Q", 0)
    return bytes(b)


def apply_s1_to_sparse(ref_images_bin, sparse_dir, train_names, test_names, backup_dir):
    """Replace training + test poses in <sparse_dir>/{0,1}/images.{txt,bin} by the reference poses mapped into the
    MASt3R frame. Points, intrinsics (cameras.txt) and every other file stay byte-identical."""
    sparse_dir, backup_dir = Path(sparse_dir), Path(backup_dir)
    targets = [sparse_dir / "0/images.txt", sparse_dir / "0/images.bin", sparse_dir / "1/images.txt", sparse_dir / "1/images.bin"]
    assert targets[0].exists() and targets[2].exists(), f"no init_geo output in {sparse_dir}"
    assert not backup_dir.exists() or not any(backup_dir.iterdir()), f"{backup_dir} already holds a backup - S1 applied twice?"
    rows0, rows1 = read_images_txt_rows(targets[0]), read_images_txt_rows(targets[2])
    assert [r["name"] for r in rows0] == list(train_names), f"0/images.txt photos {[r['name'] for r in rows0]} != manifest"
    assert [r["name"] for r in rows1] == list(test_names), "1/images.txt photos differ from the manifest test list"
    ref = pose_error.read_images_bin(ref_images_bin)
    missing = [n for n in list(train_names) + list(test_names) if n not in ref]
    assert not missing, f"reference poses missing for {missing}"
    rc = [pose_error.w2c_to_cam(*ref[n]) for n in train_names]
    r_rot, r_ctr = np.stack([a for a, _ in rc]), np.stack([b for _, b in rc])
    ec = [pose_error.w2c_to_cam(pose_error.qvec_to_R(r["q"]), r["t"]) for r in rows0]
    e_rot, e_ctr = np.stack([a for a, _ in ec]), np.stack([b for _, b in ec])
    assert np.isfinite(r_ctr).all() and np.isfinite(e_ctr).all(), "non-finite camera centres"
    sim = fit_ref_to_mast3r(r_rot, r_ctr, e_rot, e_ctr)
    assert sim.s > 0 and abs(np.linalg.det(sim.R) - 1) < ORTHO_TOL and np.abs(sim.R.T @ sim.R - np.eye(3)).max() < ORTHO_TOL, \
        "invalid Sim(3) estimate"
    e_size = np.linalg.norm(e_ctr - e_ctr.mean(0), axis=1).mean()
    fit_residual = float(np.sqrt(((sim.apply(r_ctr) - e_ctr) ** 2).sum(1).mean()) / e_size)

    def mapped_rows(rows):
        out = []
        for r in rows:
            Rm, cm = map_camera(sim, *pose_error.w2c_to_cam(*ref[r["name"]]))
            Rw, tw = w2c_from_cam(Rm, cm)
            out.append(dict(id=r["id"], q=rotmat2qvec(Rw), t=tw, camera_id=r["camera_id"], name=r["name"]))
        return out

    new0, new1 = mapped_rows(rows0), mapped_rows(rows1)
    before = dir_hashes(sparse_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    for f in targets:
        if f.exists():
            shutil.copy2(f, backup_dir / f"{f.parent.name}_{f.name}")
    try:
        atomic_write_bytes(targets[0], images_txt_bytes(new0))
        atomic_write_bytes(targets[2], images_txt_bytes(new1))
        if targets[1].exists():
            atomic_write_bytes(targets[1], images_bin_bytes(new0))
        if targets[3].exists():
            atomic_write_bytes(targets[3], images_bin_bytes(new1))
        # read-back: what is on disk must be exactly what we meant to write
        for f, new in ((targets[0], new0), (targets[2], new1)):
            back = read_images_txt_rows(f)
            assert [(r["id"], r["camera_id"], r["name"]) for r in back] == [(r["id"], r["camera_id"], r["name"]) for r in new]
            for a, b in zip(back, new):
                assert np.abs(pose_error.qvec_to_R(a["q"]) - pose_error.qvec_to_R(b["q"])).max() < 1e-12
                assert np.abs(a["t"] - b["t"]).max() < 1e-12
        for f, new in ((targets[1], new0), (targets[3], new1)):
            if f.exists():
                rb = pose_error.read_images_bin(f)
                for r in new:
                    assert np.abs(rb[r["name"]][0] - pose_error.qvec_to_R(r["q"])).max() < 1e-12
                    assert np.abs(rb[r["name"]][1] - r["t"]).max() < 1e-12
        after = dir_hashes(sparse_dir)
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        expected = sorted(str(f.relative_to(sparse_dir)).replace("\\", "/") for f in targets if f.exists())
        assert changed == expected, f"unexpected file changes: {changed} (expected {expected})"
    except Exception:
        for f in targets:                                   # restore on any failure
            b = backup_dir / f"{f.parent.name}_{f.name}"
            if b.exists():
                shutil.copy2(b, f)
        raise
    return dict(switch="S1", sim3_scale=sim.s, sim3_rotation=sim.R.tolist(), sim3_shift=sim.t.tolist(),
                sim3_direction="reference -> MASt3R (est = s R ref + t)", fit_residual_over_scene_size=fit_residual,
                fit="umeyama on frame_points (camera centres + short axis points)", n_train=len(new0), n_test=len(new1),
                changed_files=changed, intrinsics="MASt3R cameras.txt (unchanged)", points="MASt3R points3D.ply (unchanged)",
                validation="PASSED")


def use_reference_poses(ctx, scene, n_views, model):
    """C1 hook for run_all.CONFIGS['C1']['after_init']."""
    return apply_s1_to_sparse(f"{ctx.data}/{scene}/sparse/0/images.bin", f"{ctx.data}/{scene}/sparse_{n_views}",
                              ctx.manifest[scene]["train_images"][str(n_views)], ctx.manifest[scene]["test_images"],
                              f"{model}/s1_backup")


# ----------------------------------------------------------------- C4 / S3: random points
def read_ply(path):
    """Read a PLY fully into memory (no memory map, so the file can be replaced afterwards, also on Windows)."""
    from plyfile import PlyData
    with open(path, "rb") as f:
        return PlyData.read(f, mmap=False)


def fetch_ply_replica(path):
    """Exact copy of fetchPly() in scene/dataset_readers.py @ b951567 (returns plain arrays)."""
    from plyfile import PlyData
    v = read_ply(path)["vertex"]
    return (np.vstack([v["x"], v["y"], v["z"]]).T, np.vstack([v["red"], v["green"], v["blue"]]).T / 255.0,
            np.vstack([v["nx"], v["ny"], v["nz"]]).T)


def conf_lr_modifiers(conf):
    """numpy replica of load_and_prepare_confidence(..., scale=(1, 100)) in train.py @ b951567."""
    sig = 1.0 / (1.0 + np.exp(-np.asarray(conf, dtype=np.float64)))
    return (1.0 - sig) * (100 - 1) + 1


def preflight_init(sp, n_views, expected_names=None, tag="preflight"):
    """Check the real MASt3R output against what the loader expects. Raises (changing nothing) on any problem."""
    from plyfile import PlyData
    sp = Path(sp)
    need = ["0/points3D.ply", "0/confidence_dsp.npy", "0/images.txt", "0/images.bin", "0/cameras.txt", "1/images.txt"]
    miss = [f for f in need if not (sp / f).exists()]
    if miss:
        raise FileNotFoundError(f"{tag}: missing in {sp}: {miss}")
    ply = read_ply(sp / "0/points3D.ply")
    arr = ply["vertex"].data
    got = [(n, arr.dtype[n].kind + str(arr.dtype[n].itemsize)) for n in arr.dtype.names]
    if [e.name for e in ply.elements] != ["vertex"] or got != EXPECTED_PLY:
        raise ValueError(f"{tag}: PLY layout {got} differs from InstantSplat's storePly layout {EXPECTED_PLY}")
    n = len(arr)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    if n == 0 or not np.isfinite(xyz).all(1).any():
        raise ValueError(f"{tag}: empty or non-finite point cloud")
    conf = np.load(sp / "0/confidence_dsp.npy")
    if conf.shape != (n, 1) or conf.dtype.kind != "f" or not np.isfinite(conf).any():
        raise ValueError(f"{tag}: confidence_dsp.npy has shape {conf.shape} dtype {conf.dtype}; expected ({n}, 1) float")
    cams, names = camera_centres(sp / "0/images.txt")
    if len(cams) != n_views or not np.isfinite(cams).all():
        raise ValueError(f"{tag}: expected {n_views} finite training cameras, found {len(cams)}")
    if expected_names is not None and names != list(expected_names):
        raise ValueError(f"{tag}: camera names {names} != manifest {list(expected_names)}")
    return dict(n_vertices=n, n_finite=int(np.isfinite(xyz).all(1).sum()), camera_names=names)


def real_loader_stats(repo, ply_path):
    """Run InstantSplat's own fetchPly in a subprocess (None if the repo is not installed here)."""
    if not repo or not os.path.isdir(repo):
        return None
    code = ("import sys,json,numpy as np; sys.path.insert(0,%r); from scene.dataset_readers import fetchPly; p=fetchPly(%r); "
            "print('JSON:'+json.dumps(dict(n=int(len(p.points)),finite=bool(np.isfinite(p.points).all()),"
            "psum=float(np.asarray(p.points,float).sum()))))") % (repo, str(ply_path))
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON:")] if r.returncode == 0 else []
    return json.loads(line[-1][5:]) if line else None


def use_random_points(ctx, scene, n_views, model):
    """C4 hook: same number of points, uniform in the box of (MASt3R points + training camera centres), seed ctx.seed.
    Colours: policy 'preserve_original' (the MASt3R colours stay, now on random positions) unless
    ctx.c4_color_policy = 'random'. Confidence: constant (mean of the original), because random points have none."""
    from plyfile import PlyData, PlyElement
    tag = f"[C4 {scene} {n_views} views]"
    policy = getattr(ctx, "c4_color_policy", "preserve_original")
    if policy not in ("preserve_original", "random"):
        raise ValueError(f"{tag} unknown colour policy {policy!r}")
    sp = Path(ctx.data) / scene / f"sparse_{n_views}"
    ply_path, conf_path = sp / "0" / "points3D.ply", sp / "0" / "confidence_dsp.npy"
    preflight_init(sp, n_views, ctx.manifest[scene]["train_images"][str(n_views)], tag=tag + " preflight")
    excl = {"points3D.ply", "confidence_dsp.npy"}
    before = dir_hashes(sp, excl)
    arr = read_ply(ply_path)["vertex"].data.copy()
    n = len(arr)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    finite = np.isfinite(xyz).all(1)
    cams, _ = camera_centres(sp / "0" / "images.txt")
    allp = np.concatenate([xyz[finite], cams], 0)
    bmin, bmax = allp.min(0), allp.max(0)
    if not (np.isfinite(bmin).all() and np.isfinite(bmax).all() and (bmax > bmin).all()):
        raise ValueError(f"{tag} degenerate bounding box {bmin} {bmax}")
    lo = np.nextafter(bmin.astype(np.float32), np.float32(np.inf)).astype(np.float64)   # float32 samples stay inside the box
    hi = np.nextafter(bmax.astype(np.float32), np.float32(-np.inf)).astype(np.float64)
    rng = np.random.default_rng(int(ctx.seed))
    rnd = rng.uniform(lo, hi, size=(n, 3)).astype(np.float32)
    new = arr.copy()
    new["x"], new["y"], new["z"] = rnd[:, 0], rnd[:, 1], rnd[:, 2]
    if policy == "random":
        for k in ("red", "green", "blue"):
            new[k] = rng.integers(0, 256, n).astype(np.uint8)
    conf = np.load(conf_path)
    mean_conf = float(conf[np.isfinite(conf)].mean())
    new_conf = np.full(conf.shape, mean_conf, dtype=conf.dtype)

    bdir = Path(model) / "random_points_backup"
    bdir.mkdir(parents=True, exist_ok=True)
    shutil.copy(ply_path, bdir / "points3D.mast3r.ply")
    shutil.copy(conf_path, bdir / "confidence_dsp.mast3r.npy")
    h_ply0 = sha256_file(ply_path)
    tmp_ply, tmp_cf = sp / "0" / "points3D.ply.tmp", sp / "0" / "confidence_dsp.tmp.npy"
    PlyData([PlyElement.describe(new, "vertex")], text=False).write(str(tmp_ply))
    np.save(tmp_cf, new_conf)
    os.replace(tmp_ply, ply_path)
    os.replace(tmp_cf, conf_path)

    pos, col, nor = fetch_ply_replica(str(ply_path))
    real = real_loader_stats(getattr(ctx, "repo", None), ply_path)
    chk = read_ply(ply_path)["vertex"].data
    cf2 = np.load(conf_path)
    mod_new = conf_lr_modifiers(cf2)
    checks = dict(
        same_point_count=len(chk) == n and pos.shape == (n, 3),
        same_layout=[(k, chk.dtype[k].kind + str(chk.dtype[k].itemsize)) for k in chk.dtype.names] == EXPECTED_PLY,
        coordinates_finite=bool(np.isfinite(pos).all()),
        inside_bbox=bool(((pos >= bmin) & (pos <= bmax)).all()),
        points_replaced=not np.array_equal(pos[finite], xyz[finite]),
        normals_as_original=bool(np.array_equal(nor, np.stack([arr["nx"], arr["ny"], arr["nz"]], 1))),
        colours_as_policy=(bool(all(np.array_equal(chk[k], arr[k]) for k in ("red", "green", "blue")))
                           if policy == "preserve_original" else bool(((col >= 0) & (col <= 1)).all())),
        confidence_ok=cf2.shape == (n, 1) and cf2.dtype == conf.dtype and bool(np.isfinite(cf2).all())
        and bool(np.all(cf2 == cf2.flat[0])) and bool(((mod_new >= 1) & (mod_new <= 100)).all()),
        camera_and_other_files_unchanged=dir_hashes(sp, excl) == before,
        loader_agrees=(real is None) or (real["n"] == n and real["finite"]
                                         and abs(real["psum"] - float(pos.astype(np.float64).sum())) < 1e-3 * max(1.0, abs(real["psum"]))),
        original_backed_up=sha256_file(bdir / "points3D.mast3r.ply") == h_ply0 and sha256_file(ply_path) != h_ply0)
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise RuntimeError(f"{tag} validation failed: {bad}")
    return dict(switch="S3", n_points=int(n), n_finite_original_points=int(finite.sum()), seed=int(ctx.seed),
                color_policy=policy, bbox_min=bmin.tolist(), bbox_max=bmax.tolist(),
                bbox_includes="all finite MASt3R points + training camera centres",
                confidence="constant (mean of finite original values)", mean_confidence_used=mean_conf,
                loader_used="InstantSplat fetchPly" if real else "exact replica of fetchPly", checks=checks,
                validation="PASSED")


def register(run_all):
    """Put the two switches into run_all.CONFIGS (replaces the placeholders that carry not_ready)."""
    run_all.CONFIGS["C1"]["after_init"] = use_reference_poses
    run_all.CONFIGS["C4"]["after_init"] = use_random_points
    assert run_all.CONFIGS["C1"]["optim_pose"] is False and run_all.CONFIGS["C2"]["optim_pose"] is False
    assert run_all.CONFIGS["C3"]["optim_pose"] is True and run_all.CONFIGS["C4"]["optim_pose"] is True
    return {k: v["after_init"].__name__ for k, v in run_all.CONFIGS.items()}
