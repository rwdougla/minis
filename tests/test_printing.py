import numpy as np
import pytest
import trimesh

from minismith import printing
from minismith.printing import Options


def person(sword_radius=None):
    """A crude Z-up figure: torso, head, two legs, optionally a thin sword."""
    parts = [
        trimesh.creation.box((8, 5, 14), trimesh.transformations.translation_matrix((0, 0, 17))),
        trimesh.creation.icosphere(3, 3.5).apply_translation((0, 0, 26)),
        trimesh.creation.box((3, 4, 11), trimesh.transformations.translation_matrix((-2.4, 0, 5.5))),
        trimesh.creation.box((3, 4, 11), trimesh.transformations.translation_matrix((2.4, 0, 5.5))),
    ]
    if sword_radius:
        sword = trimesh.creation.cylinder(sword_radius, 14, sections=16)
        sword.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
        parts.append(sword.apply_translation((10, 0, 18)))
    return trimesh.boolean.union(parts, engine="manifold")


def width_at(mesh, x):
    section = mesh.section((1, 0, 0), (x, 0, 0))
    return section.extents[1:].min()


def test_voxelize_matches_volume_and_position():
    box = trimesh.creation.box((4, 6, 8)).apply_translation((1, 2, 3))
    grid, origin = printing.voxelize(box, 0.1, 1.0)
    assert grid.sum() * 0.1**3 == pytest.approx(box.volume, rel=0.03)
    centre = np.argwhere(grid).mean(0) * 0.1 + origin
    assert centre == pytest.approx([1, 2, 3], abs=0.06)


def test_result_is_printable_and_scaled():
    mesh, report = printing.prepare(person(), Options(height=32))
    assert mesh.is_watertight and mesh.volume > 0
    assert report.base == 25
    assert mesh.extents[2] == pytest.approx(32 + printing.BASE_HEIGHT - printing.SINK, abs=0.05)
    assert mesh.bounds[0][2] == pytest.approx(0, abs=1e-4)
    assert not report.warnings


def test_thick_figure_is_left_alone():
    assert printing.reinforcement(person(), 0.6) is None


def test_thin_sword_is_thickened_and_body_is_not():
    figure = person(sword_radius=0.12)
    plain, _ = printing.prepare(figure, Options(height=29.5, min_thickness=0, base=0))
    thick, report = printing.prepare(figure, Options(height=29.5, min_thickness=0.8, base=0))
    # The figure is re-centred on its feet, so measure near the sword's tip.
    x = plain.bounds[1][0] - 3
    assert width_at(plain, x) < 0.3
    assert width_at(thick, x) == pytest.approx(0.8, abs=0.15)
    assert any("thickened" in note for note in report.notes)
    assert thick.volume - plain.volume < 0.8**2 * 18


def test_holes_are_repaired():
    figure = person()
    figure.update_faces(np.arange(len(figure.faces)) % 40 != 0)
    assert not figure.is_watertight
    mesh, report = printing.prepare(figure, Options(height=29.5, base=0))
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(person().volume, rel=0.03)
    assert any("rebuilt" in note for note in report.notes)


def test_cavity_is_filled_and_crumb_removed():
    outer = trimesh.creation.box((10, 10, 10))
    inner = trimesh.creation.box((6, 6, 6))
    inner.invert()
    crumb = trimesh.creation.box((0.5, 0.5, 0.5)).apply_translation((9, 0, 0))
    solid = printing.to_solid(trimesh.util.concatenate([outer, inner, crumb]), printing.Report())
    assert solid.volume() == pytest.approx(1000, rel=1e-3)


def test_floating_part_is_reported():
    floating = trimesh.creation.icosphere(2, 2).apply_translation((12, 0, 22))
    _, report = printing.prepare(trimesh.util.concatenate([person(), floating]), Options())
    assert any("float" in warning for warning in report.warnings)


def test_small_base_is_reported():
    _, report = printing.prepare(person(), Options(base=6))
    assert report.base == 6 and any("base" in warning for warning in report.warnings)


def test_y_up_files_are_turned_upright(tmp_path):
    tall = trimesh.creation.box((1, 5, 2))
    tall.export(tmp_path / "a.glb")
    tall.export(tmp_path / "a.stl")
    assert printing.load(tmp_path / "a.glb").extents == pytest.approx([1, 2, 5])
    assert printing.load(tmp_path / "a.stl").extents == pytest.approx([1, 5, 2])


def test_preview_is_written(tmp_path):
    printing.preview(person(), tmp_path / "p.png", size=100)
    assert (tmp_path / "p.png").stat().st_size > 1000


def test_tilted_figure_is_levelled():
    figure = person()
    figure.apply_transform(trimesh.transformations.rotation_matrix(np.radians(7), (1, 0.3, 0)))
    turn, angle = printing.level(figure)
    assert angle == pytest.approx(7, abs=0.1)
    figure.apply_transform(turn)
    soles = figure.vertices[:, 2] < figure.bounds[0][2] + 0.01
    assert soles.sum() >= 8  # all corners of both feet touch the floor


def test_lying_figure_is_not_stood_up():
    figure = person()
    figure.apply_transform(trimesh.transformations.rotation_matrix(np.radians(40), (1, 0, 0)))
    assert printing.level(figure)[1] <= 15


def test_solid_touching_itself_is_not_rebuilt():
    # Two boxes sharing one edge: that edge has four faces.
    pair = trimesh.creation.box((4, 4, 4)), trimesh.creation.box((4, 4, 4)).apply_translation((4, 4, 0))
    joined = trimesh.util.concatenate(pair)
    joined.merge_vertices()
    assert not joined.is_watertight
    report = printing.Report()
    assert printing.to_solid(joined, report).volume() == pytest.approx(128)
    assert not report.notes
