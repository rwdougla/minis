"""Turn a generated mesh into a print-ready miniature.

Repair, scale, reinforce parts too thin to print, add a base. Units are mm,
Z is up. The sculpted surface itself is never resampled when the input is
already a valid solid; reinforcement and base are merged in by exact booleans.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import edt
import numpy as np
import trimesh
from manifold3d import Manifold, ManifoldError, Mesh, OpType
from scipy import ndimage
from skimage.measure import marching_cubes

BASE_SIZES = (25.0, 32.0, 40.0, 50.0, 60.0, 80.0, 100.0)
BASE_HEIGHT = 3.0
SINK = 0.4  # how far the feet are pushed into the base


@dataclass
class Options:
    height: float = 32.0
    min_thickness: float = 0.4
    base: float | None = None  # None picks a size, 0 leaves the base off
    level: bool = True         # stand the figure flat on its feet
    up: str | None = None      # None: Z for STL files, Y for everything else


@dataclass
class Report:
    size: tuple[float, float, float] = (0.0, 0.0, 0.0)
    triangles: int = 0
    base: float = 0.0
    notes: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# --- mesh <-> solid -----------------------------------------------------------

def _to_manifold(vertices, faces) -> Manifold | None:
    mesh = Mesh(np.asarray(vertices, np.float32), np.asarray(faces, np.uint32))
    mesh.merge()
    try:
        solid = Manifold(mesh)
    except ManifoldError:
        return None
    return None if solid.is_empty() else solid


def to_trimesh(solid: Manifold) -> trimesh.Trimesh:
    mesh = solid.to_mesh()
    return trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=True)


def _rebuild(mesh: trimesh.Trimesh, cells: int = 480) -> Manifold:
    """Re-extract a broken mesh as a solid.

    Rays through a hole get inside and outside wrong, but rarely along all
    three axes at the same spot, so every voxel takes a majority vote.
    """
    pitch = float(mesh.extents.max()) / cells
    votes, origin = 0, mesh.bounds[0] - 3 * pitch
    for axes in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        turned = trimesh.Trimesh(mesh.vertices[:, axes], mesh.faces, process=False)
        inside, _ = voxelize(turned, pitch, 3 * pitch)
        votes = votes + inside.transpose(np.argsort(axes)).astype(np.int8)
    smooth = ndimage.gaussian_filter((votes >= 2).astype(np.float32), 0.8)
    solid = _isosurface(smooth, 0.5, origin, pitch) if smooth.max() > 0.5 else None
    if solid is None:
        raise ValueError("This mesh is too broken to turn into a solid.")
    return solid


def _isosurface(field: np.ndarray, level: float, origin: np.ndarray, pitch: float) -> Manifold | None:
    vertices, faces, _, _ = marching_cubes(field, level)
    mesh = trimesh.Trimesh(vertices * pitch + origin, faces, process=True)
    if mesh.volume < 0:
        mesh.invert()
    return _to_manifold(mesh.vertices, mesh.faces)


def to_solid(mesh: trimesh.Trimesh, report: Report) -> Manifold:
    mesh = mesh.copy()
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    # Manifold is the judge here. trimesh's is_watertight also rejects solids
    # that merely touch themselves along an edge, which are fine.
    if _to_manifold(mesh.vertices, mesh.faces) is None:
        report.notes.append("the mesh had holes or bad edges, so its surface was rebuilt")
        rebuilt = to_trimesh(_rebuild(mesh))
        mesh = trimesh.Trimesh(rebuilt.vertices, rebuilt.faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    solid = _to_manifold(*_shells(mesh, report))
    if solid is None:
        raise ValueError("This mesh could not be repaired into a solid.")
    # Merge shells that overlap each other.
    return Manifold.batch_boolean(solid.decompose(), OpType.Add)


def _shells(mesh: trimesh.Trimesh, report: Report) -> tuple[np.ndarray, np.ndarray]:
    """Remove crumbs and internal cavities, one connected shell at a time."""
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    a, b, c = (mesh.triangles - mesh.bounds.mean(0)).transpose(1, 0, 2)
    volumes = np.bincount(labels, np.einsum("ij,ij->i", a, np.cross(b, c)) / 6)
    # A cavity faces inwards, so its volume is negative. Dropping it fills it,
    # which matters for resin: cavities trap liquid.
    keep = volumes > 0.002 * volumes.max()
    if not keep.all():
        report.notes.append(f"removed {(~keep).sum()} loose crumbs or internal cavities")
    return mesh.vertices, mesh.faces[keep[labels]]


# --- ray casting on a grid -----------------------------------------------------

def _column_hits(triangles: np.ndarray, shape: tuple[int, int]):
    """Intersect vertical rays at integer (x, y) with triangles in grid units.

    Returns (ix, iy, z, triangle index) for every hit.
    """
    # A tiny shift keeps rays off shared edges and vertices.
    xy = triangles[:, :, :2] + np.array([1.234e-4, 2.718e-4])
    low = np.maximum(np.ceil(xy.min(1)), 0).astype(np.int64)
    high = np.minimum(np.floor(xy.max(1)), np.array(shape) - 1).astype(np.int64)
    width = np.maximum(high - low + 1, 0)
    count = width[:, 0] * width[:, 1]
    tri = np.repeat(np.arange(len(triangles)), count)
    step = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
    ix = low[tri, 0] + step // width[tri, 1]
    iy = low[tri, 1] + step % width[tri, 1]

    a, b, c = xy[tri, 0], xy[tri, 1], xy[tri, 2]
    p = np.stack([ix, iy], 1)

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    area = cross(b - a, c - a)
    flat = area == 0
    area[flat] = 1
    v = cross(p - a, c - a) / area
    w = cross(b - a, p - a) / area
    hit = ~flat & (v >= 0) & (w >= 0) & (v + w <= 1)
    tri, v, w = tri[hit], v[hit], w[hit]
    z = triangles[tri, 0, 2] * (1 - v - w) + triangles[tri, 1, 2] * v + triangles[tri, 2, 2] * w
    return ix[hit], iy[hit], z, tri


def voxelize(mesh: trimesh.Trimesh, pitch: float, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """Inside/outside at voxel centres, from the winding number along Z."""
    origin = mesh.bounds[0] - pad
    shape = np.ceil((mesh.extents + 2 * pad) / pitch).astype(int) + 1
    triangles = (mesh.triangles - origin) / pitch
    ix, iy, z, tri = _column_hits(triangles, (shape[0], shape[1]))
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    up = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
    winding = np.zeros(shape, np.int8)
    np.add.at(winding, (ix, iy, np.ceil(z).astype(int)), np.where(up[tri] < 0, 1, -1).astype(np.int8))
    return np.cumsum(winding, axis=2, dtype=np.int8) != 0, origin


# --- reinforcement ---------------------------------------------------------------

def _distance(inside: np.ndarray) -> np.ndarray:
    """Distance in voxels from each True voxel to the nearest False one."""
    return edt.edt(np.asfortranarray(inside), parallel=min(os.cpu_count() or 1, 8))


def reinforcement(mesh: trimesh.Trimesh, thickness: float) -> Manifold | None:
    """A solid that thickens every part of the mesh thinner than `thickness`.

    A part is thin where a ball of that diameter does not fit. Sharp edges and
    corners of thick parts also fail that test, but only within a fraction of
    the ball's radius, so they are left alone and stay crisp.
    """
    radius = thickness / 2
    pitch = max(thickness / 7, float(mesh.extents.max()) / 480)
    solid, origin = voxelize(mesh, pitch, 2 * thickness)
    depth = _distance(solid) * pitch
    core = depth >= radius
    if core.any():
        to_core = _distance(~core) * pitch
        thin = solid & (to_core > 1.85 * radius)
    else:
        thin = solid
    # Middle of the thin part: local maxima of the depth.
    middle = thin & (depth >= ndimage.maximum_filter(depth, size=3) - 0.75 * pitch)
    # Skip specks: thickening them would only add beads to fine surface detail.
    labels, found = ndimage.label(middle, np.ones((3, 3, 3)))
    lengths = [max(s.stop - s.start for s in box) * pitch for box in ndimage.find_objects(labels)]
    middle &= np.array([False, *(length >= thickness for length in lengths)])[labels]
    if not middle.any():
        return None
    distance = _distance(~middle) * pitch
    distance = ndimage.gaussian_filter(np.minimum(distance, 3 * radius), 1.0)
    return _isosurface(-distance, -radius, origin, pitch)


def level(mesh: trimesh.Trimesh, limit: float = 15.0) -> tuple[np.ndarray, float]:
    """Rotation that stands the figure flat on its feet, and its angle.

    The picture's camera tilt leaks into the sculpt. The figure would come to
    rest on the convex hull face below its centre of mass, so make that face
    horizontal. Larger tilts than `limit` are a pose, not an error.
    """
    hull = mesh.convex_hull
    centre = mesh.center_mass
    normals = hull.face_normals
    tilt = np.degrees(np.arccos(np.clip(-normals[:, 2], -1, 1)))
    down = np.flatnonzero(tilt <= limit)
    if len(down) == 0:
        return np.eye(4), 0.0
    # Of all faces, the one straight below is where the line through the centre
    # of mass along that face's own normal leaves the hull.
    distance = np.einsum("ij,ij->i", hull.triangles[down, 0] - centre, normals[down])
    feet = centre + distance[:, None] * normals[down]
    corners = trimesh.triangles.points_to_barycentric(hull.triangles[down], feet)
    resting = down[(corners >= -1e-6).all(1)]
    if len(resting) == 0:
        return np.eye(4), 0.0
    face = resting[np.argmax(hull.area_faces[resting])]
    return trimesh.geometry.align_vectors(normals[face], (0, 0, -1)), float(tilt[face])


# --- assembly ----------------------------------------------------------------------

def _pick_base(footprint: float, wanted: float | None, report: Report) -> float:
    needed = 2 * footprint + 1.0
    if wanted is None:
        return next((s for s in BASE_SIZES if s >= needed), BASE_SIZES[-1])
    if 0 < wanted < needed:
        report.warnings.append(f"the feet need a base of about {needed:.0f} mm, but {wanted:.0f} mm was requested")
    return wanted


def prepare(mesh: trimesh.Trimesh, options: Options) -> tuple[trimesh.Trimesh, Report]:
    """Return a print-ready mesh. The input must already be Z-up."""
    report = Report()
    figure = to_solid(mesh, report)
    if options.level:
        turn, angle = level(to_trimesh(figure))
        if angle > 0.5:
            figure = figure.transform(turn[:3, :4])
            report.notes.append(f"tilted the figure {angle:.1f} degrees to stand flat on its feet")
    x0, y0, z0, x1, y1, z1 = figure.bounding_box()
    figure = figure.translate((-(x0 + x1) / 2, -(y0 + y1) / 2, -z0)).scale((options.height / (z1 - z0),) * 3)

    if options.min_thickness > 0:
        extra = reinforcement(to_trimesh(figure), options.min_thickness)
        if extra is not None:
            before = figure.volume()
            figure = figure + extra
            # Reinforcement may bulge below the soles; keep the original floor.
            figure = figure.trim_by_plane((0, 0, 1), 0)
            report.notes.append(
                f"thickened parts thinner than {options.min_thickness:g} mm "
                f"(+{100 * (figure.volume() / before - 1):.1f}% material)"
            )

    vertices = np.asarray(figure.to_mesh().vert_properties[:, :3])
    feet = vertices[vertices[:, 2] < 0.04 * options.height][:, :2]
    centre = (feet.min(0) + feet.max(0)) / 2
    footprint = float(np.linalg.norm(feet - centre, axis=1).max())
    base = _pick_base(footprint, options.base, report)
    if base > 0:
        disc = Manifold.cylinder(BASE_HEIGHT, base / 2, base / 2 - 0.8, 128)
        figure = disc + figure.translate((-centre[0], -centre[1], BASE_HEIGHT - SINK))
    report.base = base

    loose = len([p for p in figure.decompose() if p.volume() > 0])
    if loose > 1:
        report.warnings.append(f"{loose - 1} part(s) float free of the figure and need supports or a new seed")

    result = to_trimesh(figure)
    centre_of_mass = np.linalg.norm(result.center_mass[:2])
    if base > 0 and centre_of_mass > 0.4 * base:
        report.warnings.append("the figure is top-heavy for its base and may tip over")
    report.size = tuple(float(v) for v in result.extents)
    report.triangles = len(result.faces)
    return result, report


def load(path: Path, up: str | None = None) -> trimesh.Trimesh:
    """Load a mesh and turn it Z-up."""
    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path} contains no mesh")
    up = up or ("z" if path.suffix.lower() == ".stl" else "y")
    if up == "y":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    return mesh


def preview(mesh: trimesh.Trimesh, path: Path, size: int = 720) -> None:
    """Save front, side, back and other-side views, side by side."""
    from PIL import Image

    views = []
    span = float(max(mesh.extents[2], np.hypot(*mesh.extents[:2]))) * 1.04
    middle = mesh.bounds.mean(0)
    light = np.array([-0.45, 0.55, 0.7]) / np.linalg.norm([-0.45, 0.55, 0.7])
    for degrees in (0, 90, 180, 270):
        turn = np.radians(degrees)
        c, s = np.cos(turn), np.sin(turn)
        # Camera looks along +Y: screen x = X, screen y = Z, towards viewer = -Y.
        camera = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        triangles = ((mesh.triangles - middle) @ camera.T) * size / span + np.array([size / 2, size / 2, 0])
        shades = np.clip(mesh.face_normals @ camera.T @ light, 0, 1) * 0.75 + 0.2
        ix, iy, z, tri = _column_hits(triangles, (size, size))
        order = np.argsort(z, kind="stable")  # nearest is written last
        ix, iy, tri = ix[order], iy[order], tri[order]
        image = np.full((size, size), 255, np.uint8)
        image[size - 1 - iy, ix] = (shades[tri] * 235).astype(np.uint8)
        views.append(image)
    Image.fromarray(np.concatenate(views, axis=1)).save(path)
