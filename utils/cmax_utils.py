import cv2
import numpy as np
from math import cos

from scipy.interpolate import griddata

from utils.hdf_utils import HdfStructure


class CMaxGenerator:
    def __init__(self, cfg):
        self.site = cfg['site']
        self.start_elev, self.end_elev = cfg['elevations']
        self.params_filter = cfg['params_filter']
        self.params_filter_ranges = cfg['params_filter_ranges']
        self.params_filter_keys = cfg['params_filter_keys']
        self.image_resolution = cfg['image_resolution']
        self.bounding_box_width = cfg['bounding_box_width']
        self.vrad_filter = cfg['vrad_filter']
        self.vrad_filter_range = cfg['vrad_filter_range']
        self.sites_rotation_angles = cfg['sites_rotation_angles']
        self.dbz_filter = cfg['dbz_filter']

        # Initialize hdf reader
        self.hdf_reader = None

    def gen_cmax(self, file_path, param='VRAD'):
        # Update hdf reader with the new file
        self.update_hdf_reader(file_path)
        # Merge polar arrays to a single polar array with max value of vrad
        cmax_polar_arr = self.gen_polar_cmax(param=param)
        # Interpolate the merged array to cartesian coordinates
        cartes_arr = self.interp_polar_to_cartes(cmax_polar_arr)
        return np.float32(cartes_arr)

    def gen_polar_cmax(self, param='VRAD'):
        # Create a list of polar arrays for each elevation
        polar_ppi_elevations = self.gen_polar_elevations(param)
        # Merge polar arrays to a single polar array with max value of vrad (because vrad is most important for birds)
        return self.max_merge_images(polar_ppi_elevations, param)

    def gen_polar_elevations(self, param):
        # Get the elevations
        elev_list = self.get_elevations()
        # Generate polar arrays for each elevation
        return [self.gen_polar_param(elev, param=param) for elev in elev_list]

    def gen_polar_param(self, elev, param='VRAD'):
        # Extract the parameter array
        param_arr = self.extract_and_process_polar_data(elev, param=param)
        # Filter the data
        filtered_arr = self.filter_polar_data(param_arr, elev)
        # Cut and project the array
        return self.project_as_ppi(filtered_arr, elev, self.get_elevations()[0])

    def extract_and_process_polar_data(self, elev, param='VRAD'):
        # Extract the polar data array from the HDF
        polar_val = self.extract_polar_array(elev, param=param)
        # Filter the polar data by vrad
        filtered_polar_arr = self.filter_polar_vrad(polar_val)
        # Rotate the polar data if needed
        return self.rotate_polar_data(filtered_polar_arr)

    def extract_polar_array(self, elev, param='VRAD'):
        # Get the string of the parameter in the hdf
        return next(v[0][1] for v in self.hdf_reader.get_hdf_params_elev((elev, elev), param).values() if v)

    def filter_polar_data(self, arr, elev):
        # Generate filter mask
        filter_mask = self.gen_filter_mask(elev)
        if filter_mask is None:
            return arr
        # Apply mask
        temp_arr = arr.copy()
        temp_arr[~filter_mask] = np.nan
        # Return masked array
        return temp_arr

    def project_as_ppi(self, arr, elev, lowest_elev):
        # Slice the polar data till the edge of the bounding box
        sliced_arr = self.fit_polar_arr_to_box(arr, elev)
        # Get the maximal range bins for lowest elevation (arbitrary which to pick)
        max_r_px_elev_min = self.get_max_r_px(lowest_elev)
        # Resize the array to the shape of the lowest elevation (to make all arrays have uniform shape)
        return cv2.resize(sliced_arr, (max_r_px_elev_min, 360), interpolation=cv2.INTER_NEAREST)

    def max_merge_images(self, images, param):
        # Stack images
        stacked_imgs = np.stack(images, axis=0)
        # Get indices of maximum values of vrad along each elevation
        max_indices = self.get_elev_merge_indices(stacked_imgs, param)
        # Get maximum values along the new dimension
        return np.take_along_axis(stacked_imgs, max_indices, axis=0)[0]

    def get_elev_merge_indices(self, stacked_imgs, param, stack_param='VRAD'):
        if param not in stack_param:
            vrad_imgs = self.gen_polar_elevations(param=stack_param)
            stacked_vrad_imgs = np.stack(vrad_imgs, axis=0)
        else:
            stacked_vrad_imgs = stacked_imgs
        # Take the absolute value, because want to take largest speeds
        stacked_abs_vrad_imgs = np.abs(stacked_vrad_imgs)
        # Turn nans to -inf
        no_nan_stack = np.nan_to_num(stacked_abs_vrad_imgs, nan=-np.inf)
        # Find indices of maximum vrads
        return np.argmax(no_nan_stack, axis=0)[None, :]

    def interp_polar_to_cartes(self, polar_arr):
        # Create cartesian coordinates which fit the polar data
        x, y = self.create_cartes_interp_coords(polar_arr)
        # Interpolate the polar data to cartesian data
        cartes_arr = self.interpolate_data(polar_arr, x, y)
        # Bound cartes array within bounding box
        return self.bound_cartes_arr(cartes_arr)

    def bound_cartes_arr(self, cartes_arr):
        # Calculate the center index of the array rounded downwards
        center_idx = cartes_arr.shape[0] // 2
        # Calculate the indices of the bounding box to have the exact needed resolution for the image
        start_idx = center_idx - self.image_resolution // 2 - 1
        end_idx = center_idx + self.image_resolution // 2 + self.image_resolution % 2 - 1
        # Bound the data to the box
        return cartes_arr[start_idx:end_idx, start_idx:end_idx]

    def interpolate_data(self, polar_arr, x, y):
        # Create cartesian grid for interpolation
        XX, YY = np.meshgrid(x, y)
        # Create cartesian grid of polar coords
        PXX, PYY = self.create_polar_to_cartes_grid(polar_arr, x)
        # Interpolate polar to cartesian data
        return self.interp_func(polar_arr, PXX, PYY, XX, YY)

    def create_cartes_interp_coords(self, polar_arr):
        # Find the maximal range of the polar data
        max_r = polar_arr.shape[1]  # * 2 ** 0.5
        # Calculate resolution needed to later on bound the cartesian data in a box with the desired image resolution
        full_polar_resolution = int(2 ** 0.5 * self.image_resolution)
        # Create array of coordinates with resolution of all polar data to later bound the data within box
        x, y = self.create_coords_arrays(-max_r, max_r, -max_r, max_r, full_polar_resolution)
        return x, y

    def create_polar_to_cartes_grid(self, polar_arr, x):
        # Get arrays of polar coordinates
        r = np.linspace(0, np.max(x), polar_arr.shape[1])
        az = np.linspace(0, 2 * np.pi, polar_arr.shape[0])
        # create a polar grid
        RR, TT = np.meshgrid(r, az)
        # convert to cartesian grid
        PXX = RR * np.sin(TT)
        PYY = RR * np.cos(TT + np.pi)
        return PXX, PYY

    def manual_interp_func(self, data, PXX, PYY, XX, YY):
        # Initialize the interpolated result
        cartes_data = np.full(XX.shape, np.nan)
        # Put polar data points on the cartesian array
        # interpolate the missing pixels by nearest

    def interp_func(self, data, PXX, PYY, XX, YY):
        return griddata(
            (PXX.flatten(), PYY.flatten()),
            data.flatten(),
            (XX, YY),
            method='nearest'
        )

    def create_coords_arrays(self, left, right, bottom, top, resolution):
        x = np.linspace(left, right, resolution)
        y = np.linspace(bottom, top, resolution)
        return x, y

    def gen_filter_mask(self, elev):
        filter_masks = []
        if self.params_filter:
            param_masks = [self.create_mask(key, elev, self.params_filter_ranges[key][0], self.params_filter_ranges[key][1]) for key in self.params_filter_keys]
            filter_masks.append(np.all(param_masks, axis=0))
        if self.dbz_filter:
            dbz = self.extract_and_process_polar_data(elev, param='DBZ')
            filter_masks.append(np.isfinite(dbz))
        if filter_masks:
            return np.all(filter_masks, axis=0)
        else:
            return None

    def create_mask(self, param, elev, low, high):
        # Generate the parameter array
        param_arr = self.extract_and_process_polar_data(elev, param=param)
        # Create a boolean mask with the given thresholds
        return ((param_arr >= low) & (param_arr <= high)) | np.isnan(param_arr)

    def filter_polar_vrad(self, values: np.ndarray):
        if not self.vrad_filter:
            return values

        low, high = self.vrad_filter_range
        mask = (values < low) | (values > high)
        values[mask] = np.nan
        return values

    def rotate_polar_data(self, arr):
        # Rotate if rotation for the site is specified in the config
        if self.site in self.sites_rotation_angles:
            return np.roll(arr, self.sites_rotation_angles[self.site], axis=0)
        else:
            return arr

    def fit_polar_arr_to_box(self, arr, elev):
        px_to_box_edge = self.get_max_r_px(elev)
        # Slice the array
        return arr[:, :px_to_box_edge]

    def get_max_r_px(self, elev):
        # Get the maximal range needed - corner of bounding box
        dist_to_box_edge = 2 ** 0.5 * self.bounding_box_width / 2 / cos(np.deg2rad(elev))
        # Divide by range resolution to get the array pixel value
        return int(dist_to_box_edge / self.hdf_reader.get_bin_res(elev))

    def get_elevations(self):
        # Return the values of the elevations
        elevs = self.hdf_reader.get_real_elevs(self.start_elev, self.end_elev)
        if elevs:
            return elevs
        else:
            raise ValueError("No scans found in elevation range. Please change elevations range.")

    def update_hdf_reader(self, file_path):
        if self.hdf_reader is None:
            # Initialize a new hdf reader if none exists
            self.hdf_reader = HdfStructure(file_path)
        else:
            # Update the hdf reader structure for the new file
            self.hdf_reader.update(file_path)

