"""Compile static Unity collision surfaces, without visual mesh or texture export."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gc
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from .catalog import EXP, levels, verify


def xyz(v):
    return [v.x, v.y, v.z]


def local_matrix(tf):
    """Unity's local TRS for column vectors. Scale belongs before rotation."""
    q = tf.m_LocalRotation
    x, y, z, w = quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    s = 2 / float(quat @ quat) if quat @ quat > 1e-20 else 0
    if not s:
        raise ValueError("Invalid quaternion")
    mat = np.eye(4)
    mat[:3, :3] = np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    ) * xyz(tf.m_LocalScale)
    mat[:3, 3] = xyz(tf.m_LocalPosition)
    if not np.isfinite(mat).all():
        raise ValueError("Non-finite transform")
    return mat


def world_matrix(tf):
    world = np.eye(4)
    seen = set()
    while True:
        go = tf.m_GameObject.read()
        if not go.m_IsActive:
            return None
        world = local_matrix(tf) @ world
        parent = tf.m_Father
        if not parent:
            if not np.isfinite(world).all():
                raise ValueError("Non-finite transform hierarchy")
            return world
        if parent in seen:
            raise ValueError("Transform cycle")
        seen.add(parent)
        tf = parent.read()


def transform(points, mat):
    return np.asarray(points, dtype=np.float64) @ mat[:3, :3].T + mat[:3, 3]


def triangles_for(vertices, indices, mirrored=False):
    faces = np.asarray(indices, dtype=np.int64)
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or np.any(faces < 0)
        or np.any(faces >= len(vertices))
    ):
        raise ValueError("Invalid collider indices")
    if mirrored:
        faces = faces[:, [0, 2, 1]]
    triangles = vertices[faces].astype(np.float32)
    if not np.isfinite(triangles).all():
        raise ValueError("Non-finite geometry")
    a, b, c = np.moveaxis(triangles.astype(np.float64), 1, 0)
    n = np.cross(b - a, c - a)
    return triangles[np.einsum("ij,ij->i", n, n) > 1e-16]


def mesh_parts(ref):
    from UnityPy.helpers.MeshHelper import MeshHandler

    if ref.m_FileID:
        external = ref.assetsfile.externals[ref.m_FileID - 1].path
        if external.lower() == "library/unity default resources":
            # Built-in Unity primitive meshes are referenced by id only.
            if ref.m_PathID == 10210:
                v = np.array(
                    [[-0.5, -0.5, 0], [-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0]]
                )
                return v, [np.array([[0, 1, 2], [0, 2, 3]])], "Quad"
            if ref.m_PathID == 10202:
                return box_parts(np.zeros(3), np.ones(3))
            raise ValueError(f"Unknown built-in collider {ref.m_PathID}")
    mesh = ref.read()
    handler = MeshHandler(mesh)
    handler.process()
    vertices = np.asarray(handler.m_Vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Invalid collider vertices")
    groups = []
    for block, faces in zip(mesh.m_SubMeshes, handler.get_triangles(), strict=True):
        idx = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        idx += block.baseVertex or 0
        groups.append(idx)
    return vertices, groups, mesh.m_Name


def box_parts(center, size):
    from .geometry import box

    center = np.asarray(center, dtype=float)
    radius = np.asarray(size, dtype=float) * 0.5
    vertices = box(center - radius, center + radius).reshape(-1, 3)
    return vertices, [np.arange(len(vertices)).reshape(-1, 3)], ""


def convex_faces(vertices, groups):
    from scipy.spatial import ConvexHull

    # Unity's cooked hull is unavailable. Use referenced points only.
    indices = np.unique(np.concatenate(groups))
    if np.any(indices < 0) or np.any(indices >= len(vertices)):
        raise ValueError("Invalid convex indices")
    points = vertices[indices]
    hull = ConvexHull(points)
    faces = indices[hull.simplices]
    a, b, c = np.moveaxis(vertices[faces], 1, 0)
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return [faces]


def ladder_bounds(points, groups, world, renderer=None):
    # A MeshFilter may be a static batch shared by multiple objects. Its
    # vertices already use the batch root's space (world for scene batches).
    if renderer and (batch := renderer.m_StaticBatchInfo).subMeshCount:
        start = batch.firstSubMesh
        end = start + batch.subMeshCount
        if not 0 <= start < end <= len(groups):
            raise ValueError("Invalid ladder submesh range")
        groups = groups[start:end]
        root = renderer.m_StaticBatchRoot
        world = world_matrix(root.read()) if root else np.eye(4)
        if world is None:
            raise ValueError("Inactive ladder batch root")
    indices = np.unique(np.concatenate(groups))
    if not len(indices) or np.any(indices < 0) or np.any(indices >= len(points)):
        raise ValueError("Invalid ladder indices")
    vertices = transform(points[indices], world).astype(np.float32)
    lo, hi = vertices.min(0), vertices.max(0)
    if not (np.isfinite(vertices).all() and (hi > lo).all()):
        raise ValueError("Invalid ladder bounds")
    return [lo, hi]


def compile_bundle(path):
    import UnityPy

    digest = verify(path)
    env = UnityPy.load(path.read_bytes())
    return compile_objects(env.objects, digest)


def compile_objects(readers, digest):
    pieces = []
    tags = []
    zones = []
    materials = {}
    ladders = []
    stats = Counter()
    for reader in readers:
        if reader.type.name != "GameObject":
            continue
        obj = reader.read()
        types = {}
        for slot in obj.m_Component:
            ref = slot.component
            if ref:
                types.setdefault(ref.type.name, []).append(ref)
        lower = obj.m_Name.lower()
        ladder = obj.m_Tag == 20005 or lower.startswith("ladderzone")
        unsupported = {k for k in types if k.endswith("Collider")} - {
            "MeshCollider",
            "BoxCollider",
        }
        if lower == "fpsguy" and unsupported == {"CapsuleCollider"}:
            stats["player_capsules"] += 1
            continue
        if unsupported:
            raise ValueError(f"Unsupported collider types {sorted(unsupported)}")
        cols = types.get("MeshCollider", []) + types.get("BoxCollider", [])
        # Some levels have a tagged ladder volume but no physical collider.
        if ladder and not cols:
            cols = types.get("MeshFilter", [])
        if not cols:
            continue
        stats["sources"] += len(cols)
        sources = []
        for ref in cols:
            kind = ref.type.name
            source = ref.read()
            if kind != "BoxCollider" and not source.m_Mesh:
                stats["null_mesh"] += 1
            elif kind != "MeshFilter" and (
                not source.m_Enabled or (source.m_IsTrigger and not ladder)
            ):
                stats["disabled_or_trigger"] += 1
            else:
                sources.append((kind, source))
        if not sources:
            continue
        if obj.m_Layer == 11 and lower.startswith("cloud"):
            stats["clouds"] += len(sources)
            continue
        if (
            "Rigidbody" in types
            or "Animator" in types
            or "nocollide" in re.sub("[ _-]", "", lower)
        ):
            stats["nonstatic"] += len(sources)
            continue
        world = world_matrix(types["Transform"][0].read())
        if world is None:
            stats["inactive"] += len(sources)
            continue
        if np.linalg.det(world[:3, :3]) == 0:
            stats["zero_scale"] += len(sources)
            continue
        names = []
        render_mesh = None
        renderer = None
        if "MeshRenderer" in types and "MeshFilter" in types:
            render_mesh = types["MeshFilter"][0].read().m_Mesh
            renderer = types["MeshRenderer"][0].read()
            names = [m.read().m_Name if m else "" for m in renderer.m_Materials]
        for kind, source in sources:
            if kind == "BoxCollider":
                points, groups, mesh_name = box_parts(
                    xyz(source.m_Center), xyz(source.m_Size)
                )
                stats["boxes"] += 1
                labels = []
            else:
                points, groups, mesh_name = mesh_parts(source.m_Mesh)
                labels = names if render_mesh == source.m_Mesh else []
                if kind == "MeshCollider" and source.m_Convex and not ladder:
                    groups = convex_faces(points, groups)
                    labels = []
                    stats["convex_hulls"] += 1
            if ladder:
                batch = renderer if kind == "MeshFilter" else None
                ladders.append(ladder_bounds(points, groups, world, batch))
                stats["ladders"] += 1
                continue
            vertices = transform(points, world)
            stats["solid"] += 1
            mirror = np.linalg.det(world[:3, :3]) < 0
            for i, faces in enumerate(groups):
                tris = triangles_for(vertices, faces, mirror)
                stats["degenerate"] += len(faces) - len(tris)
                if not len(tris):
                    continue
                name = labels[i] if i < len(labels) else ""
                number = materials.setdefault(name, len(materials))
                zone = obj.m_Tag == 20006 or "collisionzone" in (
                    lower + mesh_name.lower() + name.lower()
                )
                pieces.append(tris)
                tags.append(np.full(len(tris), number, dtype=np.int32))
                zones.append(np.full(len(tris), zone, dtype=bool))
    if not pieces:
        raise ValueError(
            f"No solid geometry, {stats['null_mesh']} null meshes in {stats['sources']} sources"
        )
    arrays = dict(
        triangles=np.concatenate(pieces),
        material_ids=np.concatenate(tags),
        material_names=np.array(list(materials)),
        zone=np.concatenate(zones),
        ladders=np.asarray(ladders, dtype=np.float32).reshape(-1, 2, 3),
        source_sha256=np.array(digest),
        schema=np.array(1, dtype=np.int32),
    )
    return arrays, stats


def save(path, out=EXP / "maps"):
    arrays, stats = compile_bundle(path)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    dest = out / (path.stem + ".npz")
    with tempfile.NamedTemporaryFile(dir=out, delete=False) as fp:
        tmp = Path(fp.name)
        try:
            np.savez_compressed(fp, **arrays)
            fp.flush()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    t = arrays["triangles"]
    return dict(
        file=dest.name,
        triangles=len(t),
        zone=int(arrays["zone"].sum()),
        materials=len(arrays["material_names"]),
        source_sha256=str(arrays["source_sha256"]),
        **stats,
    )


def build(path, out):
    try:
        return dict(source=path.name, **save(path, out))
    except Exception as exc:
        return dict(source=path.name, error=f"{type(exc).__name__}: {exc}")
    finally:
        gc.collect()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        type=Path,
        nargs="*",
        help="Defaults to latest catalog versions in --source",
    )
    parser.add_argument("--source", type=Path, default=EXP / "bundles")
    parser.add_argument("--out", type=Path, default=EXP / "maps")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    paths = args.paths or [
        args.source / f"{r['level']}_{max(r['versions'])}.gzip" for r in levels()
    ]
    if args.jobs < 1 or len({p.stem for p in paths}) != len(paths):
        parser.error("Expected positive --jobs and unique output names")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for result in pool.map(build, paths, [args.out] * len(paths)):
            rows.append(result)
            print(json.dumps(result), flush=True)
    if args.summary:
        args.summary.write_text(json.dumps(rows, indent=2) + "\n")
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
