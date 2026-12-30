"""Static Unity-space collision queries. Coordinates are XYZ, Y points up."""

from dataclasses import dataclass
from math import floor, isfinite
from numbers import Real

import numpy as np

Point = tuple[float, float, float]
EPS = 1e-6


def point(p) -> Point:
    try:
        values = tuple(p)
    except TypeError:
        raise ValueError("Expected three coordinates") from None
    if len(values) != 3:
        raise ValueError("Expected three coordinates")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("Coordinates must be finite numbers")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Coordinates must be finite numbers") from None
        if not isfinite(number):
            raise ValueError("Non-finite point")
        result.append(number)
    return tuple(result)


def box(lo, hi):
    """Twelve outward-facing triangles for a closed axis-aligned box."""
    x, y, z = point(lo)
    X, Y, Z = point(hi)
    if not (x < X and y < Y and z < Z):
        raise ValueError("Empty box")
    vertices = np.array(
        [
            [x, y, z],
            [X, y, z],
            [X, y, Z],
            [x, y, Z],
            [x, Y, z],
            [X, Y, z],
            [X, Y, Z],
            [x, Y, Z],
        ],
        dtype=np.float32,
    )
    faces = [
        (0, 1, 2, 3),
        (4, 7, 6, 5),
        (0, 4, 5, 1),
        (2, 6, 7, 3),
        (0, 3, 7, 4),
        (1, 5, 6, 2),
    ]
    return vertices[[tri for a, b, c, d in faces for tri in ((a, b, c), (a, c, d))]]


def demo_scene():
    """Flat arena, central cover, low step, jump ledge and a high platform."""
    return Scene(
        np.concatenate(
            [
                box((-10, -1, -8), (10, 0, 8)),
                box((-1, 0, -2), (1, 3, 2)),
                box((3.5, 0, -6.5), (5.5, 0.25, -4.5)),
                box((4.5, 0, 3.5), (6.5, 0.8, 5.5)),
                box((-8.5, 0, 3.5), (-5.5, 3, 6.5)),
            ]
        )
    )


@dataclass(frozen=True)
class Hit:
    distance: float
    position: Point
    triangle: int


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


class Scene:
    """Read-only triangles with a sparse XZ index and two-sided ray tests."""

    def __init__(self, triangles, cell_size=4.0):
        if not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("Invalid spatial cell")
        self.cell_size = cell_size
        t = np.array(triangles, dtype=np.float32, order="C", copy=True)
        if t.ndim != 3 or t.shape[1:] != (3, 3) or not np.isfinite(t).all():
            raise ValueError("Expected finite triangles[N,3,3]")
        t.flags.writeable = False
        self.triangles = t
        self._lo, self._hi = t.min(axis=1), t.max(axis=1)
        # Plane normal and dual basis for barycentric coordinates.
        a = t[:, 0].astype(float)
        b, c = t[:, 1] - a, t[:, 2] - a
        n = np.cross(b, c)
        n2 = dot(n, n)
        valid = n2 > 1e-18
        n2[~valid] = 1
        self._normal = n / np.sqrt(n2)[:, None]
        self._u = np.cross(c, n) / n2[:, None]
        self._v = np.cross(n, b) / n2[:, None]
        self._all = np.flatnonzero(valid)
        lower = np.floor((self._lo[:, [0, 2]].astype(float) - EPS) / cell_size).astype(
            np.int64
        )
        upper = np.floor((self._hi[:, [0, 2]].astype(float) + EPS) / cell_size).astype(
            np.int64
        )
        # Build the sparse XZ cell lists vectorized: large maps like area 1
        # have 300k+ triangles, where the old per-triangle Python loop took
        # ~3 s inside the WebSocket ingest lock (exceeding the 5 s browser
        # batch timeout).  Preserve ascending triangle ids per cell.
        # Cell lookup uses a compact integer key -> ordinal dictionary plus
        # flat id/start arrays: area 1 alone has ~475k occupied cells, where
        # building a per-cell Python list/ndarray took seconds inside the
        # ingest lock.  ``_cell`` returns a read-only slice view.
        self._cell_lookup = {}
        self._cell_starts = np.zeros(1, dtype=np.int64)
        self._cell_ids = np.empty(0, dtype=np.intp)
        self._cell_origin = (0, 0)
        self._cell_span = 1
        self._cell_max_i = -1
        self._cell_max_j = -2
        ids = self._all
        if len(ids):
            x = lower[ids, 0]
            z = lower[ids, 1]
            X = upper[ids, 0]
            Z = upper[ids, 1]
            widths = X - x + 1
            heights = Z - z + 1
            counts = widths * heights
            small = counts <= 64
            self._big = np.asarray(ids[~small], dtype=np.intp)
            small_ids = ids[small]
            if len(small_ids):
                sw = widths[small]
                sc = counts[small]
                total = int(sc.sum())
                rep_ids = np.repeat(small_ids, sc)
                starts = np.cumsum(sc) - sc
                offs = np.arange(total, dtype=np.int64) - np.repeat(starts, sc)
                w_rep = np.repeat(sw, sc)
                ci = np.repeat(x[small], sc) + offs % w_rep
                cj = np.repeat(z[small], sc) + offs // w_rep
                order = np.lexsort((rep_ids, cj, ci))
                ci, cj = ci[order], cj[order]
                rep_ids = rep_ids[order]
                change = np.flatnonzero(
                    (ci[1:] != ci[:-1]) | (cj[1:] != cj[:-1])
                ) + 1
                bounds = np.concatenate(([0], change, [total]))
                cell_ci = ci[bounds[:-1]]
                cell_cj = cj[bounds[:-1]]
                origin_i = int(cell_ci.min())
                origin_j = int(cell_cj.min())
                span_j = int(cell_cj.max()) - origin_j + 1
                keys = (cell_ci - origin_i) * span_j + (cell_cj - origin_j)
                self._cell_lookup = dict(zip(keys.tolist(),
                                             range(len(keys))))
                self._cell_starts = bounds.astype(np.int64, copy=False)
                self._cell_ids = np.asarray(rep_ids, dtype=np.intp)
                self._cell_origin = (origin_i, origin_j)
                self._cell_span = span_j
                self._cell_max_i = int(cell_ci.max())
                self._cell_max_j = int(cell_cj.max())
        else:
            self._big = np.empty(0, dtype=np.intp)
        # A long ray often visits many new cells in one tick. Keep the four
        # bounds contiguous instead of gathering all six columns on every miss.
        self._large_bounds = (self._lo[self._big, 0], self._hi[self._big, 0],
                              self._lo[self._big, 2], self._hi[self._big, 2])
        self._large_cells = {}

    def _cell(self, ix, iz):
        """Return triangle ids covering XZ cell (ix, iz), if any."""
        oi, oj = self._cell_origin
        if not isinstance(ix, int):
            ix = int(ix)
        if not isinstance(iz, int):
            iz = int(iz)
        # Guard the packed key range: a cell outside the map rectangle must
        # not alias another (ix, iz) after the linear encoding.
        if (ix < oi or ix > self._cell_max_i
                or iz < oj or iz > self._cell_max_j):
            return None
        key = (ix - oi) * self._cell_span + (iz - oj)
        ordinal = self._cell_lookup.get(key)
        if ordinal is None:
            return None
        return self._cell_ids[self._cell_starts[ordinal]:
                              self._cell_starts[ordinal + 1]]

    def _index(self, x, z, X, Z):
        x, z, X, Z = (floor(t / self.cell_size) for t in (x, z, X, Z))
        if (X - x + 1) * (Z - z + 1) > 128:
            return self._all
        if len(self._big) and (x, z) == (X, Z):
            key = x, z
            if key not in self._large_cells:
                # Large landscape triangles are shared by many cells. Only
                # materialize the overlap lists in the queried neighbourhood.
                ids = self._big
                left, right, bottom, top = self._large_bounds
                s = self.cell_size
                hits = (
                    (left <= (x + 1) * s + EPS)
                    & (right >= x * s - EPS)
                    & (bottom <= (z + 1) * s + EPS)
                    & (top >= z * s - EPS)
                )
                local = self._cell(x, z)
                self._large_cells[key] = (
                    ids[hits] if local is None else np.concatenate((local, ids[hits]))
                )
            return self._large_cells[key]
        if len(self._big) and (X - x + 1) * (Z - z + 1) <= 8:
            return np.unique(
                np.concatenate(
                    [
                        self._index(
                            i * self.cell_size,
                            j * self.cell_size,
                            i * self.cell_size,
                            j * self.cell_size,
                        )
                        for i in range(x, X + 1)
                        for j in range(z, Z + 1)
                    ]
                )
            )
        groups = [
            ids
            for i in range(x, X + 1)
            for j in range(z, Z + 1)
            if (ids := self._cell(i, j)) is not None
        ]
        if not groups:
            return self._big
        if len(self._big):
            groups.append(self._big)
        return groups[0] if len(groups) == 1 else np.unique(np.concatenate(groups))

    def _ray_cells(self, x0, z0, x1, z1):
        """Cells crossed by the segment in XZ (supercover DDA, not its bbox)."""
        s = self.cell_size
        ix, iz = floor(x0 / s), floor(z0 / s)
        ix1, iz1 = floor(x1 / s), floor(z1 / s)
        if (ix, iz) == (ix1, iz1):
            return self._index(x0, z0, x1, z1)
        dx, dz = x1 - x0, z1 - z0
        stepx = 1 if dx > 0 else -1 if dx < 0 else 0
        stepz = 1 if dz > 0 else -1 if dz < 0 else 0
        inf = float("inf")
        cells = {(ix, iz)}
        steps = 0
        limit = abs(ix1 - ix) + abs(iz1 - iz) + 8
        while (ix, iz) != (ix1, iz1) and steps <= limit:
            steps += 1
            if stepx > 0:
                tx = ((ix + 1) * s - x0) / dx
            elif stepx < 0:
                tx = (ix * s - x0) / dx
            else:
                tx = inf
            if stepz > 0:
                tz = ((iz + 1) * s - z0) / dz
            elif stepz < 0:
                tz = (iz * s - z0) / dz
            else:
                tz = inf
            if abs(tx - tz) <= 1e-12:
                if stepx:
                    cells.add((ix + stepx, iz))
                if stepz:
                    cells.add((ix, iz + stepz))
                ix += stepx
                iz += stepz
                t = tx
            elif tx < tz:
                ix += stepx
                t = tx
            else:
                iz += stepz
                t = tz
            cells.add((ix, iz))
            if t > 1.0 + 1e-9:
                break
        parts = [
            self._index(i * s, j * s, i * s, j * s)
            for i, j in cells
        ]
        if not parts:
            return self._big
        if len(parts) == 1:
            return parts[0]
        return np.unique(np.concatenate(parts))

    def _inside(self, ids, delta):
        u, v = dot(self._u[ids], delta), dot(self._v[ids], delta)
        return (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)

    def cast(self, a, b, *, include_start=False):
        """Closest intersection inside the open segment, excluding endpoint contact.

        ``include_start`` also accepts a crossing exactly at the start point.
        Chorded sweeps use it so a wall face lying on a chord boundary cannot
        be skipped by both neighbouring chords.
        """
        a, b = np.asarray(point(a)), np.asarray(point(b))
        d = b - a
        length = float(np.linalg.norm(d))
        if length <= 2 * EPS:
            return None
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        ids = self._ray_cells(a[0], a[2], b[0], b[2])
        ids = ids[
            ((self._lo[ids] <= hi + EPS) & (self._hi[ids] >= lo - EPS)).all(axis=1)
        ]
        if not len(ids):
            return None
        n = self._normal[ids]
        den = dot(n, d)
        numer = dot(n, self.triangles[ids, 0] - a)
        parallel = np.abs(den) > 1e-12 * length
        t = np.divide(numer, den, out=np.zeros_like(den), where=parallel)
        if include_start:
            hit = parallel & (t >= -EPS / length) & (t < 1 - EPS / length)
        else:
            hit = (t > EPS / length) & (t < 1 - EPS / length)
        ids, t = ids[hit], t[hit]
        if not len(ids):
            return None
        inside = self._inside(ids, a + t[:, None] * d - self.triangles[ids, 0])
        if not inside.any():
            return None
        j = int(np.argmin(np.where(inside, t, np.inf)))
        return Hit(float(t[j] * length), point(a + t[j] * d), int(ids[j]))

    def visible(self, a, b, *, include_start=False) -> bool:
        return self.cast(a, b, include_start=include_start) is None

    def floors(self, x, z, min_up=0.7):
        """All sufficiently flat intersections, including different storeys."""
        x, _, z = point((x, 0, z))
        if not 0 < min_up <= 1:
            raise ValueError("Invalid slope cosine")
        ids = self._index(x, z, x, z)
        ids = ids[np.abs(self._normal[ids, 1]) >= min_up]
        if not len(ids):
            return ()
        a, n = self.triangles[ids, 0], self._normal[ids]
        y = (
            a[:, 1]
            - (
                (x - a[:, 0].astype(float)) * n[:, 0]
                + (z - a[:, 2].astype(float)) * n[:, 2]
            )
            / n[:, 1]
        )
        delta = np.empty((len(ids), 3))
        delta[:, 0], delta[:, 1], delta[:, 2] = x, y, z
        hit = self._inside(ids, delta - a)
        return tuple(sorted({round(float(h), 5) for h in y[hit]}))

    def free(self, a, b, radius, height, step=0.0):
        """Continuous swept standing box. Ignore shallow contacts on walkable slopes."""
        a, b = np.asarray(point(a)), np.asarray(point(b))
        if not (0 < radius < np.inf and 0 <= step < height < np.inf):
            raise ValueError("Invalid swept volume")
        lo = np.minimum(a, b) + (-radius, EPS * 10, -radius)
        hi = np.maximum(a, b) + (radius, height, radius)
        ids = self._index(lo[0], lo[2], hi[0], hi[2])
        ids = ids[((self._lo[ids] <= hi) & (self._hi[ids] >= lo)).all(axis=1)]
        if not len(ids):
            return True
        # Separating axes for a triangle and axis-aligned box. The interval
        # of overlap along every fixed axis must share one time in [0,1].
        tri = self.triangles[ids].astype(float)
        normals = self._normal[ids]
        edges = np.roll(tri, 1, axis=1) - tri
        basis = np.eye(3)
        axes = np.concatenate(
            (
                np.broadcast_to(basis, tri.shape),
                normals[:, None],
                np.cross(edges[:, :, None], basis).reshape(len(ids), 9, 3),
            ),
            axis=1,
        )
        slopes = (np.abs(normals[:, 1]) > 0.6) & (np.abs(normals[:, 1]) < 1 - 1e-8)
        cut = np.where(slopes, step, 0) + EPS * 10
        center = a.copy()
        center[1] += height / 2
        rel = tri - center
        rel[:, :, 1] -= cut[:, None] / 2
        extent = (np.abs(axes[:, :, 0]) + np.abs(axes[:, :, 2])) * radius
        extent += np.abs(axes[:, :, 1]) * (height - cut[:, None]) / 2
        projected = np.einsum("ijk,imk->ijm", axes, rel)
        left = projected.min(axis=2) - extent
        right = projected.max(axis=2) + extent
        speed = dot(axes, b - a)
        still = np.abs(speed) < 1e-12
        possible = ~np.any(still & ((left > EPS) | (right < -EPS)), axis=1)
        speed[still] = 1
        first, last = left / speed, right / speed
        begin = np.maximum(
            0, np.where(still, -np.inf, np.minimum(first, last)).max(axis=1)
        )
        end = np.minimum(
            1, np.where(still, np.inf, np.maximum(first, last)).min(axis=1)
        )
        return not bool(np.any(possible & (begin <= end + 1e-10)))
