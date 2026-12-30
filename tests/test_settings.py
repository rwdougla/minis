from contextlib import nullcontext
from pathlib import Path

import pytest
import trimesh
from PIL import Image

from minismith import cli, settings


class FakeComfy:
    """Stands in for ComfyUI: returns an image for art and a box for a sculpt."""

    def upload(self, image):
        return image.name

    def run(self, graph):
        return [{}]

    def free(self):
        pass

    def download(self, item, target):
        if target.suffix == ".png":
            Image.new("RGB", (8, 8)).save(target)
        else:
            trimesh.creation.box((1, 3, 1)).export(target)
        return target


@pytest.fixture
def minismith(tmp_path, monkeypatch):
    """Run the command line with a fake ComfyUI and output in tmp_path/out."""
    monkeypatch.setattr(cli.comfy, "session", lambda port: nullcontext(FakeComfy()))
    monkeypatch.setattr(cli.models, "missing", lambda group: [])
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (20, 30)).save("me.png")
    return lambda *argv: cli.run(cli.build_parser().parse_args(argv))


def folders():
    return sorted(p.name for p in Path("out").iterdir())


def test_every_step_is_recorded(minismith):
    minismith("make", "me.png", "--prompt", 'a "wizard" élf', "--name", "kevin", "--seed", "4", "--height", "40")
    assert folders() == ["kevin_4"]
    saved = settings.load(Path("out/kevin_4"))
    assert list(saved) == ["art-4.png", "sculpt.glb", "mini.stl"]
    assert saved["art-4.png"]["source"] == str(Path("me.png").resolve())
    assert saved["art-4.png"]["prompt"] == 'a "wizard" élf'
    assert saved["art-4.png"]["seed"] == saved["sculpt.glb"]["seed"] == 4
    assert saved["mini.stl"]["height"] == 40 and saved["mini.stl"]["base"] >= 25


def test_each_variant_has_its_own_folder_and_sculpt_continues_there(minismith):
    # make passes an empty name and seed when they are not set.
    minismith("art", "me.png", "--prompt", "elf", "--name", "", "--seed", "", "--variants", "3")
    assert folders() == ["me_1", "me_2", "me_3"]
    minismith("sculpt", "out/me_3/art-3.png", "--name", "", "--seed", "")
    assert folders() == ["me_1", "me_2", "me_3"]
    assert settings.load(Path("out/me_3"))["sculpt.glb"]["seed"] == 3

    # Another sculpt seed gets its own folder and keeps the art's history.
    minismith("sculpt", "out/me_3/art-3.png", "--seed", "8")
    assert settings.load(Path("out/me_8"))["sculpt.glb"]["source_settings"]["prompt"] == "elf"


def test_stl_is_exported_again_next_to_its_sculpt(minismith):
    minismith("make", "me.png", "--prompt", "elf", "--name", "kevin", "--seed", "2")
    minismith("stl", "out/kevin_2/sculpt.glb", "--name", "", "--height", "50")
    minismith("stl", "out/kevin_2/sculpt.glb", "--name", "big", "--height", "75")
    assert folders() == ["big_2", "kevin_2"]
    assert settings.load(Path("out/kevin_2"))["mini.stl"]["height"] == 50


def test_mesh_from_elsewhere_has_no_seed(minismith):
    trimesh.creation.box((1, 3, 1)).export("ogre.glb")
    minismith("stl", "ogre.glb")
    assert folders() == ["ogre"]


def test_damaged_file_is_replaced(tmp_path):
    (tmp_path / settings.FILE_NAME).write_text("{oops")
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    settings.record(image, image, seed=1)
    assert settings.load(tmp_path)["a.png"]["seed"] == 1
