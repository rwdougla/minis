"""Command line: art, sculpt, stl, or all of them with `make`."""

from __future__ import annotations

import argparse
import os
import re
import signal
import sys
import tempfile
import time
from pathlib import Path

from . import comfy, graphs, models, printing, settings

THICKNESS = {"resin": 0.4, "filament": 1.0}
MESH_TYPES = {".glb", ".gltf", ".obj", ".ply", ".stl"}


class UsageError(Exception):
    pass


def input_file(text: str) -> Path:
    if not text:
        raise UsageError("No input file given. With make, set IMAGE=path/to/file.")
    path = Path(text).expanduser()
    if not path.is_file():
        raise UsageError(f"No such file: {path}")
    return path


def output_dir(args, source: Path, seed: int | None) -> Path:
    """OUT/NAME_SEED, or OUT/NAME for a mesh whose seed is not known."""
    name = re.sub(r"[^\w.-]+", "-", args.name or source.stem).strip("-.")
    if not name:
        raise UsageError("Give the mini a NAME with letters or digits in it.")
    path = Path(args.out) / (name if seed is None else f"{name}_{seed}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def follow_source(args, source: Path) -> None:
    """Continue with the name and seed of a file this program made earlier."""
    made = settings.load(source.parent).get(source.name)
    if not made:
        return
    seed = made.get("seed")
    if not args.name:
        args.name = source.resolve().parent.name.removesuffix(f"_{seed}")
    if args.seed is None:
        args.seed = seed


def clean_image(source: Path, folder: Path) -> Path:
    """Upright, plain RGB copy without EXIF data such as GPS position."""
    import pillow_heif
    from PIL import Image, ImageOps, UnidentifiedImageError

    pillow_heif.register_heif_opener()
    try:
        image = ImageOps.exif_transpose(Image.open(source))
    except UnidentifiedImageError as error:
        raise UsageError(f"{source} is not a readable image") from error
    image.thumbnail((2048, 2048))
    image = image.convert("RGBA")
    flat = Image.new("RGB", image.size, "white")
    flat.paste(image, mask=image.getchannel("A"))
    target = folder / "input.png"
    flat.save(target)
    return target


def need_models(*groups: str) -> None:
    for group, target in (("core", "models"), ("refine", "models-refine")):
        if group in groups and models.missing(group):
            raise UsageError(f"Model weights are missing. Run `make {target}`.")


def timed(label: str, action):
    print(f"{label} ...", flush=True)
    start = time.monotonic()
    result = action()
    print(f"  done in {time.monotonic() - start:.0f} s", flush=True)
    return result


def run_art(client, args, source: Path) -> list[Path]:
    if args.kind == "photo" and not args.prompt.strip():
        raise UsageError('A photo needs a prompt, e.g. PROMPT="an elven ranger". For drawings add --kind drawing.')
    with tempfile.TemporaryDirectory() as tmp:
        image = client.upload(clean_image(source, Path(tmp)))
    saved = []
    for seed in range(args.seed, args.seed + args.variants):
        graph = graphs.art(image, args.prompt, args.kind, seed, args.quality)
        files = timed(f"Drawing character art (seed {seed})", lambda: client.run(graph))
        saved.append(client.download(files[0], output_dir(args, source, seed) / f"art-{seed}.png"))
        settings.record(
            saved[-1], source, kind=args.kind, prompt=args.prompt, seed=seed, quality=args.quality,
            full_prompt=graphs.art_prompt(args.prompt, args.kind), **settings.tools(graph),
        )
        print(f"  {saved[-1]}")
    return saved


def run_sculpt(client, args, art: Path, folder: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        image = client.upload(clean_image(art, Path(tmp)))
    graph = graphs.sculpt(image, args.seed, args.resolution, args.refine, args.faces)
    files = timed("Sculpting the 3D mesh", lambda: client.run(graph))
    path = client.download(files[0], folder / "sculpt.glb")
    settings.record(
        path, art, seed=args.seed, resolution=args.resolution, refine=args.refine, faces=args.faces,
        **settings.tools(graph),
    )
    client.free()
    print(f"  {path}")
    return path


def run_stl(args, mesh_path: Path, folder: Path) -> Path:
    options = printing.Options(
        height=args.height, base=args.base, up=args.up, level=not args.no_level,
        min_thickness=THICKNESS[args.printer] if args.min_thickness is None else args.min_thickness,
    )
    mesh, report = timed(
        "Preparing for print", lambda: printing.prepare(printing.load(mesh_path, options.up), options)
    )
    target = folder / "mini.stl"
    if target.resolve() == mesh_path.resolve():
        raise UsageError(f"{target} is also the input; choose another NAME.")
    mesh.export(target)
    printing.preview(mesh, folder / "preview.png")
    settings.record(
        target, mesh_path, height=options.height, printer=args.printer, min_thickness=options.min_thickness,
        base=report.base, level=options.level, up=options.up, size_mm=[round(v, 2) for v in report.size],
        triangles=report.triangles, notes=report.notes, warnings=report.warnings,
    )
    width, depth, height = report.size
    print(f"  {target}: {width:.1f} x {depth:.1f} x {height:.1f} mm, {report.triangles:,} triangles, "
          + (f"{report.base:.0f} mm base" if report.base else "no base"))
    print(f"  {folder / 'preview.png'}")
    print(f"  {folder / settings.FILE_NAME}")
    for note in report.notes:
        print(f"  note: {note}")
    for warning in report.warnings:
        print(f"  WARNING: {warning}")
    return target


def positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def not_negative(text: str) -> float:
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def seed_number(text: str) -> int | None:
    if not text:  # make passes an empty SEED when it is not set
        return None
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--name", default="", help="output folder is NAME_SEED (default: input file name)")
    common.add_argument("--out", default="out", help="where output folders go (default: out)")

    gpu = argparse.ArgumentParser(add_help=False)
    gpu.add_argument("--seed", type=seed_number, default=None,
                     help="change it to get a different result (default: 1, or the seed of the art)")
    gpu.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8188))

    art = argparse.ArgumentParser(add_help=False)
    art.add_argument("--prompt", default="", help="who the character is and what they wear")
    art.add_argument("--kind", choices=["photo", "drawing"], default="photo")
    art.add_argument("--quality", action="store_true", help="40 steps instead of 4: much slower")

    sculpt = argparse.ArgumentParser(add_help=False)
    sculpt.add_argument("--resolution", type=int, choices=[1024, 1280, 1536], default=1536)
    sculpt.add_argument("--refine", action="store_true", help="add a Direct3D-V3 detail pass (make models-refine)")
    sculpt.add_argument("--faces", type=count, default=500_000, help="triangle budget for the sculpt")

    stl = argparse.ArgumentParser(add_help=False)
    stl.add_argument("--height", type=positive, default=32.0, help="figure height in mm, without base")
    stl.add_argument("--base", type=not_negative, default=None, help="base diameter in mm; 0 for none (default: auto)")
    stl.add_argument("--printer", choices=sorted(THICKNESS), default="resin", help="sets the minimum thickness")
    stl.add_argument("--min-thickness", type=not_negative, default=None, help="mm; 0 turns thickening off")
    stl.add_argument("--no-level", action="store_true", help="keep the sculpt's tilt instead of standing it flat")
    stl.add_argument("--up", choices=["y", "z"], default=None, help="up axis of an imported mesh")

    parser = argparse.ArgumentParser(prog="minismith", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make", parents=[common, gpu, art, sculpt, stl], help="image + prompt -> STL")
    draw = commands.add_parser("art", parents=[common, gpu, art], help="image + prompt -> character art")
    draw.add_argument("--variants", type=count, default=4, help="how many to draw, with consecutive seeds")
    shape = commands.add_parser("sculpt", parents=[common, gpu, sculpt, stl], help="character art -> STL")
    fix = commands.add_parser("stl", parents=[common, stl], help="existing mesh -> printable STL")
    for command in (make, draw, shape, fix):
        command.add_argument("input")
    make.set_defaults(variants=1)
    serve = commands.add_parser("serve", help="run ComfyUI in the foreground")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8188))
    return parser


def run(args) -> None:
    if args.command == "serve":
        command = comfy.server_command(args.port)
        os.execv(command[0], command)

    source = input_file(args.input)
    is_mesh = source.suffix.lower() in MESH_TYPES
    if is_mesh != (args.command == "stl"):
        raise UsageError(f"`{args.command}` needs {'an image' if is_mesh else 'a mesh file'}, not {source.name}")
    if args.command == "stl":
        args.seed = None
        made = settings.load(source.parent).get(source.name)
        if made and not args.name:
            folder = source.parent  # re-export next to the sculpt
        else:
            follow_source(args, source)
            folder = output_dir(args, source, args.seed)
        run_stl(args, source, folder)
        return

    need_models("core", *(["refine"] if getattr(args, "refine", False) else []))
    if args.command == "sculpt":
        follow_source(args, source)
    if args.seed is None:
        args.seed = 1
    folder = output_dir(args, source, args.seed)
    with comfy.session(args.port) as client:
        art = source
        if args.command in ("make", "art"):
            art = run_art(client, args, source)[0]
        if args.command in ("make", "sculpt"):
            mesh = run_sculpt(client, args, art, folder)
    if args.command != "art":
        run_stl(args, mesh, folder)


def main() -> None:
    args = build_parser().parse_args()
    # Exit normally on `kill` too, so the job is cancelled and ComfyUI stopped.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        run(args)
    except (UsageError, comfy.ComfyError, ValueError) as error:
        sys.exit(f"error: {error}")
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
