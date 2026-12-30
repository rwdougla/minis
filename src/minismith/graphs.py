"""ComfyUI API graphs, built only from nodes that ship with ComfyUI.

Settings follow Comfy-Org's published templates for Qwen-Image-Edit-2511,
Pixal3D and Direct3D-V3. The texture half of the Pixal3D template is left out
because an STL has no colour.
"""

from __future__ import annotations

from .comfy import SUBFOLDER

ART_SIZE = (832, 1248)
NEGATIVE = (
    "cropped, out of frame, close-up, multiple people, multiple views, text, watermark, "
    "scenery, display base, pedestal, extra limbs, wispy hair, transparent parts"
)
FRAMING = (
    "Exactly one character, full body from head to boots, entire figure and all equipment inside the "
    "frame, front view at eye level."
)
MATERIAL = (
    "Unpainted light grey resin miniature sculpt with soft, even studio lighting, on a plain white "
    "background. No base, no pedestal, no text."
)
PHOTO_POSE = (
    "Standing in a stable pose with feet apart and arms slightly away from the body. Chunky, sturdy "
    "equipment with thick weapon shafts, held close to the body. Deeply sculpted costume detail, hair "
    "in solid clumps."
)


class Graph(dict):
    def add(self, class_type: str, **inputs) -> list:
        """Add a node; returns its first output. Use out() for the others."""
        key = str(len(self) + 1)
        # Dynamic inputs such as sign_mode.fill arrive as sign_mode__fill.
        self[key] = {"class_type": class_type, "inputs": {k.replace("__", "."): v for k, v in inputs.items()}}
        return [key, 0]


def out(link: list, slot: int) -> list:
    return [link[0], slot]


def art_prompt(prompt: str, kind: str) -> str:
    prompt = prompt.strip().rstrip(".")
    if kind == "drawing":
        # The drawing decides the design; generic costume wording would override it.
        who = f"This is a drawing of {prompt}. " if prompt else ""
        return (
            f"{who}Convert this drawing into a realistic three-dimensional sculpture of exactly the same "
            "character. Faithfully keep everything that is drawn: the hat or headwear, the hair and beard, "
            "the outline and length of the clothes, the belt, the pose, the proportions, and every object "
            "being held. Do not add armour or items that are not drawn. Give the shapes solid volume, "
            f"folds and surface texture. {FRAMING} {MATERIAL}"
        )
    return (
        f"Transform the person in this photo into {prompt}. Keep the person recognisable: the same "
        "face, facial hair, hairstyle, glasses if worn, and body build. Replace their clothes with "
        f"the new costume. {FRAMING} {PHOTO_POSE} {MATERIAL}"
    )


def art(image: str, prompt: str, kind: str, seed: int, quality: bool) -> Graph:
    g = Graph()
    clip = g.add("CLIPLoader", clip_name="qwen_2.5_vl_7b_fp8_scaled.safetensors", type="qwen_image", device="default")
    vae = g.add("VAELoader", vae_name="qwen_image_vae.safetensors")
    model = g.add("UNETLoader", unet_name="qwen_image_edit_2511_int8_convrot.safetensors", weight_dtype="default")
    model = g.add("ModelSamplingAuraFlow", model=model, shift=3.1)
    model = g.add("CFGNorm", model=model, strength=1.0, pre_cfg=False)
    if not quality:
        model = g.add(
            "LoraLoaderModelOnly", model=model, strength_model=1.0,
            lora_name="Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        )
    source = g.add("FluxKontextImageScale", image=g.add("LoadImage", image=image))

    def encode(text: str) -> list:
        encoded = g.add("TextEncodeQwenImageEditPlus", clip=clip, vae=vae, image1=source, prompt=text)
        return g.add(
            "FluxKontextMultiReferenceLatentMethod", conditioning=encoded,
            reference_latents_method="index_timestep_zero",
        )

    # An empty portrait canvas, not the photo's own shape, leaves room for a full body.
    canvas = g.add("EmptySD3LatentImage", width=ART_SIZE[0], height=ART_SIZE[1], batch_size=1)
    samples = g.add(
        "KSampler", model=model, positive=encode(art_prompt(prompt, kind)), negative=encode(NEGATIVE),
        latent_image=canvas, seed=seed, steps=40 if quality else 4, cfg=4.0 if quality else 1.0,
        sampler_name="euler", scheduler="simple", denoise=1.0,
    )
    decoded = g.add("VAEDecode", samples=samples, vae=vae)
    g.add("SaveImage", images=decoded, filename_prefix=f"{SUBFOLDER}/art")
    return g


def sculpt(image: str, seed: int, resolution: int, refine: bool, faces: int) -> Graph:
    g = Graph()
    loaded = g.add("LoadImage", image=image)
    matting = g.add("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors")
    mask = g.add("RemoveBackground", bg_removal_model=matting, image=loaded, resolution=1024)
    subject = g.add(
        "ImageCropToMask", images=loaded, masks=mask, width=1024, height=1024,
        pad_factor=1.1, grow_mask=0, background="#000000",
    )

    # Estimate the camera, so the mesh can be aligned with the picture.
    moge = g.add("LoadMoGeModel", model_name="moge_2_vitl_normal_fp16.safetensors")
    geometry = g.add(
        "MoGeInference", moge_model=moge, image=subject, resolution_level=9, fov_x_degrees=0.0,
        batch_size=4, force_projection=True, apply_mask=True, refine_steps=3,
    )
    fov = g.add("MoGeGeometryToFOV", moge_geometry=geometry, axis="horizontal", unit="degrees")
    vision = g.add("CLIPVisionLoader", clip_name="dino_v3_L_naf_fp32.safetensors")
    positive = g.add("Pixal3DConditioning", clip_vision_model=vision, image=subject, camera_angle_x=fov)
    negative = out(positive, 1)

    vae = g.add("VAELoader", vae_name="trellis_2_shape_vae_bf16.safetensors")
    model = g.add("UNETLoader", unet_name="pixal3d_int8_convrot.safetensors", weight_dtype="default")

    # Stage 1: rough structure.
    structure_model = g.add("CFGOverride", model=model, cfg=1.0, start_percent=0.667, end_percent=1.0)
    structure_model = g.add("RescaleCFG", model=structure_model, multiplier=0.7)
    structure_model = g.add("ModelSamplingSD3", model=structure_model, shift=5.0)
    structure = g.add(
        "KSampler", model=structure_model, positive=positive, negative=negative,
        latent_image=g.add("EmptyTrellis2LatentStructure", batch_size=1),
        seed=seed, steps=12, cfg=7.5, sampler_name="euler", scheduler="normal", denoise=1.0,
    )
    voxel = g.add("VaeDecodeStructureTrellis2", samples=structure, vae=vae, resolution="32")

    # Stage 2: shape, then the same shape at full resolution.
    shape_model = g.add("CFGOverride", model=model, cfg=1.0, start_percent=0.769, end_percent=1.0)
    shape_model = g.add("RescaleCFG", model=shape_model, multiplier=0.5)
    stage = g.add("Trellis2ShapeStage", positive=positive, negative=negative, voxel=voxel)
    shape = g.add(
        "KSampler", model=shape_model, positive=stage, negative=out(stage, 1), latent_image=out(stage, 2),
        seed=seed, steps=20, cfg=7.5, sampler_name="euler", scheduler="normal", denoise=1.0,
    )
    stage = g.add(
        "Trellis2UpsampleStage", positive=stage, negative=out(stage, 1), shape_latent=shape, vae=vae,
        target_resolution=resolution,
    )
    shape = g.add(
        "KSampler", model=shape_model, positive=stage, negative=out(stage, 1), latent_image=out(stage, 2),
        seed=seed, steps=12, cfg=7.5, sampler_name="euler", scheduler="simple", denoise=1.0,
    )
    mesh = g.add("VaeDecodeShapeTrellis", samples=shape, vae=vae)

    if refine:
        mesh = _refine(g, mesh, loaded, mask, seed)

    # "solid" closes holes and removes inner shells: one watertight surface.
    mesh = g.add(
        "RemeshMesh", mesh=mesh, resolution=1024, sign_mode="solid", sign_mode__fill=20.0, sign_mode__qef=False,
        band=1.0, project_back=0.0, fix_poles=False, smooth_iters=2, drop_small_components=0.01,
        precluster_max_verts=20_000_000,
    )
    mesh = g.add("DecimateMesh", mesh=mesh, target_face_count=faces, placement_mode="midpoint")
    g.add("SaveGLB", mesh=mesh, filename_prefix=f"{SUBFOLDER}/mesh")
    return g


def _refine(g: Graph, mesh: list, image: list, mask: list, seed: int) -> list:
    """Direct3D-V3: re-sculpt the surface at 512, then 1024 voxels.

    Its 1536 stage is left out: 1024 voxels over a 32 mm figure are already
    0.03 mm each, below what a printer resolves, and 1536 takes minutes more.
    """
    vision = g.add("CLIPVisionLoader", clip_name="dino_v3_vit_h_bf16.safetensors")
    stage = g.add(
        "Direct3DV3Conditioning", clip_vision=vision, resolution="512", mesh=mesh,
        front_image=image, front_mask=mask,
    )
    samples = None
    for size in ("512", "1024"):
        if samples is not None:
            stage = g.add("Direct3DV3UpsampleStage", positive=stage, samples=samples, resolution=size)
        model = g.add(
            "UNETLoader", unet_name=f"direct3d_v3_1.1_{size}_int8_convrot.safetensors", weight_dtype="default"
        )
        model = g.add("CFGOverride", model=model, cfg=4.0, start_percent=0.1, end_percent=0.9)
        samples = g.add(
            "KSampler", model=model, positive=stage, negative=out(stage, 1), latent_image=out(stage, 2),
            seed=seed, steps=15, cfg=1.0, sampler_name="lcm", scheduler="simple", denoise=1.0,
        )
    return g.add("Direct3DV3Decode", samples=samples)
