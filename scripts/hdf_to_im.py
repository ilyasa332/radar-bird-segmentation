import os
import glob

import cv2
import numpy as np
from tqdm import tqdm
from typing import List, Optional, Dict

from utils.cmax_utils import CMaxGenerator
from utils.config_utils import update_config_dict
from utils.image_utils import apply_viridis
from utils.io_utils import create_file_path


CMAX_DEFAULTS = {
    "site": "siteA",
    "elevations": (-2, 9),
    "params_filter": False,
    "params_filter_ranges": {"DBZ": (-10, 20),
                             "WRAD": (0.7, 5),
                             "SQI": (0.4, np.inf)},
    "params_filter_keys": ["DBZ", "WRAD", "SQI"],
    "image_resolution": 421,
    "bounding_box_width": 1e5,
    "vrad_filter": True,
    "vrad_filter_range": [-20, 20],
    "sites_rotation_angles": {"siteB": 145},
    "dbz_filter": False,
}


def hdf_list_to_im(
        hdf_paths: List[str],
        output_dir: str,
        cmax_cfg: Optional[Dict] = None,
        override: bool = False,
        group_name: Optional[str] = None,
        ext: str = 'npy'
) -> None:
    """
        Converts a list of HDF radar files into image arrays (e.g., CMAX or VRAD images)
        and saves them to disk.

        Each input HDF file is processed using a CMaxGenerator instance configured by
        the provided or default parameters. Output images are saved with consistent
        naming based on site and optional group name.

        Args:
            hdf_paths (list[str]): List of paths to HDF files to convert.
            output_dir (str): Directory where output images will be saved.
            cmax_cfg (dict, optional): Configuration dictionary for CMaxGenerator.
                If None, defaults from CMAX_DEFAULTS are used.
            override (bool, optional): Whether to overwrite existing output files.
            group_name (str, optional): Optional label added to output filenames.
                Useful when grouping multiple datasets (e.g., siteA_flocks, siteA_passerine...).
            ext (str, optional): Output file extension ('npy', 'png', etc.).
                Use npy for training and png for images
    """
    # Merge user config with defaults
    cmax_cfg = update_config_dict(CMAX_DEFAULTS, cmax_cfg or {})
    # Verify directory exists
    os.makedirs(output_dir, exist_ok=True)
    # Initialize cmax generator object
    cmax_generator = CMaxGenerator(cmax_cfg)
    # Iterate over files
    for path in tqdm(hdf_paths):
        # Get saving path
        save_path = create_file_path(path, output_dir, site=cmax_cfg['site'], group_name=group_name, ext=ext)

        # Skip path if want to avoid overriding image
        if not override:
            if os.path.exists(save_path):
                continue

        hdf_to_im(path, cmax_generator, save_path, ext=ext, vrad_filter_range=cmax_cfg['vrad_filter_range'])


def hdf_to_im(path, cmax_generator, save_path, ext='npy', vrad_filter_range=[-20, 20]):
    # Create array from the hdf
    arr = cmax_generator.gen_cmax(path, param='VRAD')
    # Save resulting array
    if ext == 'npy':
        np.save(save_path, arr)
    elif ext == 'png':
        # Convert to viridis visualization
        viridis_img = apply_viridis(arr, vmin=vrad_filter_range[0], vmax=vrad_filter_range[1])
        cv2.imwrite(save_path, viridis_img)
    else:
        raise ValueError("Extension should be either npy or png.")


if __name__ == "__main__":
    paths = []
    out_dir = r"output"
    cmax_cfg = {}
    hdf_list_to_im(paths, out_dir, cmax_cfg, ext='npy')
