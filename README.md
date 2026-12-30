# minismith

Turn a photo or a drawing, plus a prompt, into a printable tabletop miniature.
Everything runs on your own GPU.

```
make setup      # once: ComfyUI, Python packages and about 40 GB of model weights
make mini IMAGE=me.jpg PROMPT="a dwarf cleric with a warhammer and round shield" NAME=cleric
```

The result is in `out/cleric_1/`, named after `NAME` and the seed:

| File | What it is |
|---|---|
| `art-1.png` | the character art that was sculpted |
| `sculpt.glb` | the raw 3D sculpt |
| `mini.stl` | the print-ready mini, in mm, Z up |
| `preview.png` | the STL from four sides |
| `settings.json` | how each file was made: source file, prompt, seed, options and models |

## Requirements

- Linux with an NVIDIA GPU and a driver that supports CUDA 13.0. Developed on a
  48 GB RTX A6000; smaller cards are untested.
- Python 3.12 or newer with `venv`, plus `git` and `make`
- About 60 GB of free disk space

Run `make doctor` to see what is installed or missing, and `make help` for all targets.

## How it works

| Step | Tool | Target |
|---|---|---|
| 1. Image + prompt → character art | Qwen-Image-Edit-2511 | `make art` |
| 2. Character art → 3D sculpt | Pixal3D | `make sculpt` |
| 2b. Finer surface detail (optional) | Direct3D-V3 1.1 | `ARGS="--refine"` |
| 3. Sculpt → STL | this repo (trimesh, Manifold) | `make stl` |

Step 3 repairs the mesh, stands the figure flat on its feet, scales it, thickens
parts too thin to print and adds a round base.

## Getting good results

Pick the art before sculpting, because drawing is much faster. On an RTX A6000
an image takes about 7 seconds once the models are loaded (80 to 90 seconds for
the first one), and a sculpt with `--refine` about 3 minutes.

```
make serve                        # in a second terminal: keeps the models loaded
make art IMAGE=me.jpg PROMPT="an elven ranger with a longbow" NAME=ranger   # 4 variants
make sculpt IMAGE=out/ranger_3/art-3.png
```

Each variant has its own seed and folder, `ranger_1` to `ranger_4`. `make sculpt`
continues in the folder of the art you give it.

- **Drawings:** add `ARGS="--kind drawing"`. The prompt is then optional, but
  naming the character helps with rough sketches.
- **Another try:** keep the `NAME` and set `SEED=2`; the result goes to `NAME_2`.
  For sculpting, the seed changes the unseen back and sides.
- **Another size:** `make stl IMAGE=out/cleric_1/sculpt.glb ARGS="--height 40"`
  replaces the STL next to that sculpt, without using the GPU.
- **Your own meshes:** `make stl IMAGE=model.glb` works without a GPU.

Options go in `ARGS`, for example `ARGS="--height 75 --printer filament"`:

| Option | Default | Meaning |
|---|---|---|
| `--height` | 32 | height in mm without the base, including anything held overhead |
| `--printer` | `resin` | minimum thickness: 0.4 mm for `resin`, 1.0 mm for `filament` |
| `--min-thickness` | from printer | set it directly in mm; 0 turns thickening off |
| `--base` | auto | base diameter in mm; 0 for none |
| `--no-level` | off | keep the sculpt's own tilt |
| `--variants` | 4 | how many images `make art` draws |
| `--quality` | off | 40 drawing steps instead of 4 |
| `--refine` | off | extra detail pass; run `make models-refine` first |

You still need to add supports in your slicer.

## Third-party files

No third-party code or weights are stored in this repo. `make setup` installs them
in `~/.cache/minismith`; use `VENDOR_DIR=...` to put them elsewhere. Permanent
overrides go in `local.mk`, which git ignores.

- ComfyUI is pinned to a commit in the `Makefile`. To upgrade, change
  `COMFYUI_COMMIT` and run `make comfyui`.
- Weights are pinned by revision and SHA-256 in `models.toml`.
- Their licences are their own: Apache 2.0 (Qwen, Lightning) and MIT (Pixal3D,
  BiRefNet, MoGe, Direct3D-V3) as listed on Hugging Face. The bundled DINOv3
  encoders come from Meta under the DINOv3 licence.

## Privacy

Images are processed locally: ComfyUI listens on 127.0.0.1 only, with its cloud
nodes disabled. Location and other EXIF data are stripped first. ComfyUI keeps
working copies of your images; `make clean-input` deletes them, and `make clean`
deletes `out/`. `settings.json` records your prompts and the
full path of the source file. Images, meshes and `out/` are git-ignored, so they are not
committed by accident.

## Development

`make test` runs the tests, which need neither a GPU nor the model weights.
