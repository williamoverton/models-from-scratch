import argparse
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import load_file

from .diffusion import Diffusion
from .settings import ModelSettings, TrainingSettings
from .unet import UNet


def main() -> None:
    """Generate one seeded RGB PNG on CUDA from exported Doggie Diffusion weights."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("weights", type=Path, help="path to model.safetensors")
    parser.add_argument("--seed", type=int, required=True, help="random seed")
    parser.add_argument("--output", type=Path, required=True, help="output PNG path")
    args = parser.parse_args()

    # Load only the denoiser tensors; inference does not need training state.
    model = UNet(ModelSettings())
    model.load_state_dict(load_file(str(args.weights)), strict=True)
    settings = TrainingSettings()
    diffusion = Diffusion(settings.noise_levels)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    snapshots = diffusion.sample(
        model,
        batch_size=1,
        image_size=settings.image_size,
        snapshot_steps=(diffusion.noise_levels,),
        generator=generator,
    )

    # Map the final CHW sample from [-1, 1] to HWC RGB bytes.
    pixels = snapshots[diffusion.noise_levels][0].clamp(-1, 1)
    pixels = ((pixels + 1) * 127.5).round().to(torch.uint8)
    pixels = pixels.permute(1, 2, 0).contiguous().cpu()
    Image.fromarray(pixels.numpy()).save(args.output, format="PNG")
    print(f"Saved {args.output} (seed {args.seed})")
