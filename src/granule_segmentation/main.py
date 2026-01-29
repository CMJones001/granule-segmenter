# /usr/bin/env python

"""
Segment granules from a .png image and return some basic information about the granule properties.
==================================================================================================

This is a reduced version of the granule detector code used in FlickerPrint, but designed to be run
independently without any of the java dependencies, so should be much easier to install.

Also includes some prototyping

"""

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from rich import traceback
from skimage import io
from tqdm import tqdm

import granule_segmentation.detection_plots as pl
import granule_segmentation.properties_table as pt
from granule_segmentation import locator
from granule_segmentation.logging_ import setup_logger


def main(
    image_path: Path,
    save_dir: Path,
    create_plots: bool = True,
    truncate_images: Optional[bool] = None,
):
    traceback.install()
    setup_logger()

    images = _parse_input_images(image_path)
    save_dirs = SaveDirs(save_dir).create_base_dir(parents=True).create_dirs()

    if truncate_images is not None:
        logging.warning(f"Truncating to {truncate_images}/{len(images)} images")
        images = images[:truncate_images]

    granule_df: list[pd.DataFrame] = []

    for image_path in tqdm(images):
        plot_save_path = (
            save_dirs.detection_dir / f"{image_path.stem}.png" if create_plots else None
        )
        granule_df_part = process_image(image_path, plot_save_path)
        if granule_df_part is not None:
            granule_df.append(granule_df_part)

    granule_df = pd.concat(granule_df, ignore_index=True)
    full_stats_path = save_dirs.stats_dir / "full_stats.csv"
    granule_df.to_csv(full_stats_path)

    summary_table = pt.create_summary(granule_df, image_paths=images)
    summary_table.to_csv(save_dirs.stats_dir / "summary.csv")


def process_image(
    image_path: Path, plot_save_path: Optional[Path]
) -> pd.DataFrame | None:
    image = load_image(image_path)

    # Parameters copied from the defaults, work pretty well!
    # TODO: We should get this working with a configuration file or
    # cli-args.
    config = locator.GranuleDetectorConfig(
        pixel_size=1.0,
        min_size=0.3,
        max_size=3.0,
        threshold=0.1,
        overlap=0.0,
        granule_min_intensity=0.1,
        fill_threshold=0.6,
        
    )
    detector = locator.GranuleDetector(image, config=config)

    try:
        labelled_image = detector.labelled_granules
    except locator.GranuleNotFoundError:
        logging.error(f"No granule found in {image_path}")
        return None

    granule_df = pt.get_granule_properties_table(labelled_image, image)
    granule_df["im_name"] = image_path.stem

    if plot_save_path:
        image_cmap = pl.microscope_green
        pl.create_detection_plots(
            detector, image, plot_save_path, image_cmap=image_cmap
        )

    return granule_df


def load_image(image_path: Path) -> np.ndarray:
    """
    Load the image from disk.

    As these are .png it's simple, but we also don't get any metadata, so maybe not worth wrapping
    in a object?
    """
    image = io.imread(image_path)
    return image


@dataclass
class SaveDirs:
    base_dir: Path
    ext: Optional[str] = None

    def __post_init__(self):
        self.base_dir = Path(self.base_dir)

    @property
    def detection_dir(self) -> Path:
        label = "granule_detection"
        if self.ext is None:
            return self.base_dir / label
        else:
            return self.base_dir / f"{label}{self.ext}"

    @property
    def stats_dir(self) -> Path:
        label = "stats"
        if self.ext is None:
            return self.base_dir / label
        else:
            return self.base_dir / f"{label}{self.ext}"

    def create_base_dir(self, parents: bool = False) -> "SaveDirs":
        self.base_dir.mkdir(parents=parents, exist_ok=True)
        return self

    def create_dirs(self) -> "SaveDirs":
        self.detection_dir.mkdir(exist_ok=True)
        self.stats_dir.mkdir(exist_ok=True)
        return self


def _parse_input_images(image_path: Path, extension: str = "*.png") -> list[Path]:
    if image_path.is_file():
        logging.info(f"Given image {image_path} directly")
        return [image_path]

    if image_path.is_dir():
        images = list(image_path.glob(extension))
        n_images = len(images)
        if n_images == 0:
            raise SystemExit(f"No granules found in directory {image_path}")

        logging.info(f"Found {n_images} images in {image_path}")
        return images

    raise SystemExit(f"Given path {image_path} is not a file or directory")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "image_path",
        type=Path,
        help="Path to images, this can either be a directory or a path to a single image.",
    )
    parser.add_argument(
        "save_dir",
        type=Path,
        help="Location to save the images and stats, will create it if it doesn't exist.",
    )
    parser.add_argument(
        "-p",
        "--create-plots",
        action="store_true",
        help="Wether to create the plots showing the detected granules compared to the original image.",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        help="Limit the number of frames processed, mostly for testing.",
    )
    return parser.parse_args()

def run_cli():
    """Provide an entry point for the uv runner as a script."""
    args = parse_args()
    main(
        args.image_path,
        args.save_dir,
        args.create_plots,
        truncate_images=args.limit_frames,
    )

if __name__ == "__main__":
    run_cli()
