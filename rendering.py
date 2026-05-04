import argparse
from pathlib import Path
import time

from tqdm import tqdm
import numpy as np
import mitsuba as mi

mi.set_variant("llvm_ad_rgb")

from custom_bsdf.measuredbtf import MeasuredBTF

mi.register_bsdf("measuredbtf", lambda props: MeasuredBTF(props))


# Scene to render

# from scenes.cloth.scene import scene_dict
# from scenes.matpreview.scene import scene_dict
from scenes.simple_sphere.scene import scene_dict

#DEFAULT_BTF = Path(__file__).resolve().parent / "data" / "fabric02_W400xH400_L151xV151.btf"
DEFAULT_BTF = "/home/share/public_nas/haoran/ubo/fabric02_W400xH400_L151xV151.btf"


def parse_args():
    parser = argparse.ArgumentParser(description="Render a scene with the custom measured BTF BSDF.")
    parser.add_argument("--btf", default=str(DEFAULT_BTF), help="Path to a UBO2003/ATRIUM zip or UBO2014 .btf file.")
    parser.add_argument("--output", default="output.jpg", help="Output bitmap path.")
    parser.add_argument("--spp", type=int, default=16, help="Total samples per pixel.")
    parser.add_argument("--sample-per-pass", type=int, default=4, help="Samples per Mitsuba render pass.")
    parser.add_argument("--k", type=int, default=4, help="Angular nearest-neighbor count for BTF interpolation.")
    parser.add_argument("--p", type=float, default=4.0, help="Inverse-distance interpolation power.")
    parser.add_argument("--scale", type=float, default=1.0, help="Reflectance scale applied to BTF values.")
    parser.add_argument("--uv-scale", type=float, default=5.0, help="UV scale applied to the BTF texture.")
    parser.add_argument("--chunk-size", type=int, default=8192, help="Maximum BTF texel lookups evaluated per chunk.")
    parser.add_argument("--width", type=int, default=None, help="Override film width.")
    parser.add_argument("--height", type=int, default=None, help="Override film height.")
    return parser.parse_args()


def configure_scene(args) -> None:
    bsdf = scene_dict["sphere"]["bsdf"]
    bsdf["filename"] = args.btf
    bsdf["scale"] = args.scale
    bsdf["k"] = args.k
    bsdf["p"] = args.p
    bsdf["chunk_size"] = args.chunk_size
    bsdf["to_uv"] = mi.ScalarTransform4f.scale(args.uv_scale)

    film = scene_dict["sensor"]["film"]
    if args.width is not None:
        film["width"] = args.width
    if args.height is not None:
        film["height"] = args.height


def main():
    args = parse_args()
    configure_scene(args)

    spp = args.spp
    sample_per_pass = args.sample_per_pass
    if spp % sample_per_pass != 0:
        raise ValueError("spp must be a multiple of sample_per_pass")

    print("Loading scene...")
    scene = mi.load_dict(scene_dict)

    print(f"Starting rendering with {spp} spp...")
    start_time = time.time()
    if sample_per_pass > spp:
        img = mi.render(scene, spp=spp)
    else:
        # Rendering with the measured BTF tends to use a lot of memory,
        # so splitting the rendering into several passes and averaging the results.
        images = []
        for i in tqdm(range(spp // sample_per_pass)):
            img = mi.render(scene, seed=i, spp=sample_per_pass)
            images.append(img)
        img = mi.Bitmap(np.mean(images, axis=0))

    print(f"Rendering finished in {(time.time() - start_time) / 60:.2f} min.")

    mi.util.write_bitmap(args.output, img)


if __name__ == "__main__":
    main()
