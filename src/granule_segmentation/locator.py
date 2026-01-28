"""
A reduced version of the granule detector class designed to be run independantly.
"""

from functools import cached_property

import numpy as np
from dataclasses import dataclass
from typing import Optional
from skimage.feature import blob_dog
from skimage.morphology import flood
from skimage import measure, segmentation


@dataclass
class GranuleDetectorConfig:
    # The real code delays reading these until later, as we might not have a config file
    # but we need to decide what we're doing there

    # Pixel size does come from the image in theory? Or falls back to the config at least?
    pixel_size: float

    min_size: float = 0.3
    max_size: float = 3.0
    threshold: float = 0.1
    overlap: float = 0.0

    granule_min_intensity: float = 0.1
    fill_threshold: float = 0.6


@dataclass
class GranuleDetector:
    """
    Emulates the granule detector class in the FlickerPrint paper.

    Uses difference of gaussian to locate the granules (but not fill them.)
    """

    image: np.ndarray
    config: GranuleDetectorConfig

    @cached_property
    def processed_image(self) -> np.ndarray:
        # for now we just return the base image, but might want to mess around with this.
        return self.image

    @cached_property
    def granule_locations(self) -> np.ndarray:
        return self._detect_granules_dog(self.image, self.config)

    @cached_property
    def masked_granules(self) -> np.ndarray:
        """Create a masked version of the image where the granules are `coloured` by an id label."""

        def is_valid_mask(mask: Optional[np.ndarray]) -> bool:
            # Filter out granules with areas which fall outside of the threshold range.
            if mask is None:
                return False

            area = mask.sum()
            pixel_size = self.config.pixel_size
            max_size_scaled = np.pi * self.config.max_size**2 / pixel_size**2
            min_size_scaled = np.pi * self.config.min_size**2 / pixel_size**2
            return min_size_scaled < area < max_size_scaled

        masks = filter(is_valid_mask, map(self._fill_granule, self.granule_locations))
        mask_stack: np.ndarray = np.stack(list(masks))
        mask: np.ndarray = mask_stack.any(axis=0)  # type: ignore
        return mask

    @cached_property
    def labelled_granules(self) -> np.ndarray:
        """labeled"""
        n_granules = self.masked_granules.max()
        if n_granules == 0:
            raise GranuleNotFoundError

        labelled_image = measure.label(self.masked_granules)
        labelled_image = segmentation.clear_border(labelled_image)

        return labelled_image

    def _fill_granule(self, blob: tuple[float, float, float]) -> Optional[np.ndarray]:
        # Can overload here if we want to work on a different image
        y, x, r = blob
        y = int(y)
        x = int(x)

        # Move x, y to the brightest spot in the surrounding region
        x, y = self._refine_centre(x, y, radius=5)
        new_intensity = self.processed_image[x, y]

        # If the brightest point is a below a threshold then we exit early
        # TODO: Scale this by the maximum intensity of the self.processed_image
        max_intensity = self.processed_image.max()
        if new_intensity < max_intensity * self.config.granule_min_intensity:
            return None

        tolerance = new_intensity * (1.0 - self.config.fill_threshold)
        mask = flood(self.processed_image, (x, y), tolerance=tolerance, connectivity=1)

        return mask

    def _refine_centre(self, y: int, x: int, radius: int = 2):
        """Find the brightest pixel within a small area of the point.

        DoG (and LoG) do not always return the brightest spot in the blob, this can
        cause trouble with the thresholding, as the more intense areas may also be
        excluded,

        We search a grid that with edge size 2*``radius`` + 1.
        """
        width, height = self.processed_image.shape

        # Account for points chosen near the boundary of the image
        xMin = max(0, x - radius)
        xMax = min(x + radius, width - 1)
        yMin = max(0, y - radius)
        yMax = min(y + radius, height - 1)

        # Get the pixel with the highest itensity
        intensity_grid = self.processed_image[xMin : xMax + 1, yMin : yMax + 1]
        max_grid_point = np.unravel_index(intensity_grid.argmax(), intensity_grid.shape)

        # Move the point from grid coordinates to image coordinates
        x_new, y_new = max_grid_point
        x_new = xMin + x_new
        y_new = yMin + y_new

        return x_new, y_new

    def _detect_granules_dog(
        self, image: np.ndarray, config: GranuleDetectorConfig, overlap=0
    ):
        """Blob detection based on the Difference of Gaussian (DoG) method.

        This is an approximation of the LoG method that scales much better for larger
        granules, but is less able to detect smaller blobs. It retains the LoG's
        resistance to noise.

        A maximum and minimum size of granule needs be provided. If pixel_size if
        provided, then this is used to relate the size of the pixel to the physical size
        of the granule.

        Parameters
        ----------

        image : np.ndarray
            A 2D or 3D array containing the image
        min_size : float
            The minimum expected size of the granules to search for
        max_size : float
            The maximum expected size of the granules to search for
        pixel_size: float


        Returns
        -------

        blobs
            [(x, y, r), ...] : return the center points of the granules.

        """
        # TODO: Some of this logic can probably be moved into the config.
        min_sigma = _convert_to_sigma(config.min_size, config.pixel_size)
        max_sigma = _convert_to_sigma(config.max_size, config.pixel_size)

        return blob_dog(
            image,
            min_sigma,
            max_sigma,
            threshold=None,
            threshold_rel=config.threshold,
            overlap=overlap,
        )


class GranuleNotFoundError(Exception):
    """Raise this Exception if no granules are found.

    This can be useful to explicitly catch awkward edge cases where empty arrays of
    granules will cause troubles.
    """

    pass


def _convert_to_sigma(radius_physical: float, pixel_size: Optional[float]) -> float:
    # In LoG and DoG the radius is roughly, r = sqrt(2)σ.
    scale = 1.0 / np.sqrt(2)

    # TODO: I think pixel size is 1 by default, we can't actually have it undefined at this point?
    # Default to a single pixel
    if pixel_size is None:
        pixel_size = 1

    # Size in pixels of the search radius
    radius_pixels = radius_physical / pixel_size
    sigma = scale * radius_pixels

    return sigma
