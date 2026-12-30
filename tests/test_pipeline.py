import re
from pathlib import Path

import pytest
from PIL import Image

from minismith import cli, comfy, graphs, models


@pytest.mark.parametrize("graph", [
    graphs.art("a.png", "a wizard", "photo", 1, False),
    graphs.art("a.png", "", "drawing", 1, True),
    graphs.sculpt("a.png", 1, 1536, False, 1000),
    graphs.sculpt("a.png", 1, 1024, True, 1000),
])
def test_graph_links_and_models_exist(graph):
    known = {Path(m["path"]).name for m in models.load_manifest()}
    for key, node in graph.items():
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert int(value[0]) < int(key)
            if isinstance(value, str) and value.endswith(".safetensors"):
                assert value in known


def test_manifest_is_pinned():
    for model in models.load_manifest():
        assert len(model["revision"]) == 40 and len(model["sha256"]) == 64 and model["size"] > 0


def test_photo_metadata_and_rotation(tmp_path):
    photo = Image.new("RGB", (40, 20), "red")
    exif = photo.getexif()
    exif[0x0112] = 6                       # rotated 90 degrees
    exif.get_ifd(0x8825)[1] = "N"          # GPS block
    photo.save(tmp_path / "phone.jpg", exif=exif)
    cleaned = Image.open(cli.clean_image(tmp_path / "phone.jpg", tmp_path))
    assert cleaned.size == (20, 40)
    assert not cleaned.getexif()


def parse(*argv):
    return cli.build_parser().parse_args(argv)


def test_bad_input_is_explained(tmp_path):
    with pytest.raises(cli.UsageError, match="IMAGE="):
        cli.run(parse("make", ""))
    mesh = tmp_path / "a.stl"
    mesh.write_bytes(b"")
    with pytest.raises(cli.UsageError, match="needs an image"):
        cli.run(parse("sculpt", str(mesh)))


def test_output_name_cannot_escape_the_output_folder(tmp_path):
    args = parse("art", "x.png", "--name", "../../etc", "--out", str(tmp_path))
    assert cli.output_dir(args, Path("x.png"), 1).parent == tmp_path


def test_execution_errors_are_raised():
    entry = {"status": {"status_str": "error", "messages": [
        ["execution_error", {"node_type": "KSampler", "exception_message": "out of memory"}]]}}
    with pytest.raises(comfy.ComfyError, match="KSampler: out of memory"):
        comfy.Comfy._outputs(entry)


def test_make_help_lists_every_mini_option():
    makefile = (models.REPO_ROOT / "Makefile").read_text()
    text = makefile[makefile.index("define MINI_HELP"):makefile.index("endef")]
    listed = set(re.findall(r"^    (--[a-z-]+)", text, re.M))
    commands = next(a for a in cli.build_parser()._actions if a.dest == "command").choices
    options = {o for a in commands["make"]._actions for o in a.option_strings if o.startswith("--")}
    # These have their own make variable or are rarely needed.
    assert listed == options - {"--help", "--name", "--seed", "--prompt", "--port", "--out", "--up"}
