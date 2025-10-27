import re
import h5py
import numpy as np
from datetime import datetime


class HdfStructure:
    """
    This class processes HDF files to extract and organize data based on
    predefined attributes such as elevation, data types, and locations.
    It provides structured access to HDF datasets for further analysis.

    :author: David Polonsky Katz
    """
    def __init__(self, hdf_path):
        """
        Initializes the HdfStructure object with file-specific data structures and paths.
        """
        self._init_named_params()
        self.update(hdf_path)

    def update(self, path):
        """Updates internal structures for a new HDF file."""
        # Define the file path using global variables
        self.hdf_path = path
        # Initialize dictionaries and paths
        self._init_dicts()
        # Process the given HDF file to extract its format
        self.set_hdf_format(path)

    def get_hdf_params_elev(self, elevations, *args):
        """
        Extracts HDF data for the specified elevations and data types.
        """
        start, end = elevations
        start, end = self._check_selected_real_elevations(start, end)
        self._clear_dict()
        self._update_datalist(start, end, args)
        return self.data_dict

    def set_hdf_format(self, hdf_path):
        """
        Processes the HDF file to determine the format, elevations, and data types.
        """
        with h5py.File(hdf_path, "r") as f:
            # Extract site information (latitude, longitude, height)
            self._set_site(f)

            # Sort the HDF file's datasets by elevation
            keys = list(f.keys())
            sorted_keys = sorted(keys, key=self._hdf_data_sorter)

            # Extract relevant data structures and paths
            self._extract_format(sorted_keys, f)

    def _extract_format(self, sorted_keys, file):
        """
        Extracts and organizes datasets, elevations, and data types from the HDF file.
        """
        subnum = 0
        try:
            for dataset in sorted_keys:
                sub_keys = list(file[dataset].keys())
                if sub_keys:
                    subnum += 1
                    self._make_elev_dict(dataset, file, subnum)  # Create elevation dictionary

                    for datanum, subdataset in enumerate(sub_keys, start=1):
                        datasetpath = f"{dataset}/{subdataset}"
                        self._make_data_dict(file, datasetpath, datanum)  # Create data type dictionary

            # Finalize elevation and data structure settings
            self.elev_num = len(self.elev_dict)
            self._fix_elev_dict()  # Reverse the elevation dictionary if needed
            self._make_hdf_format(self.data_path)  # Set the inner HDF path format
            self._make_params_dict()  # Initialize the data dictionary

        except AttributeError as e:
            # Handle missing attributes in the class
            available_attrs = [attr for attr in dir(self) if not attr.startswith('__') and attr.endswith('name')]
            print(f"Check named parameters: {available_attrs}")

    def _fix_elev_dict(self):
        """
        Reverses the elevation dictionary if the first key is greater than 3.
        """
        if next(iter(self.elev_dict)) > 3:
            keys, values = list(self.elev_dict.keys()), list(self.elev_dict.values())
            self.elev_dict = dict(zip(keys[::-1], values))

    def _set_site(self, f):
        """
        Extracts site information (latitude, longitude, height) from the HDF file.
        """
        self.lat = f[self.where_name].attrs[self.lat_name]
        self.lon = f[self.where_name].attrs[self.lon_name]
        self.height = f[self.where_name].attrs[self.height_name]

    def _make_elev_dict(self, dataset, file, subnum):
        """
        Creates a mapping of elevation angles to dataset numbers.
        """
        where_path = dataset + self.where_name
        attrs = dict(file[where_path].attrs.items())
        elangle = attrs[self.elevation_name]
        self.elev_dict[float(elangle)] = subnum

    def _make_data_dict(self, file, datasetpath, datanum):
        """
        Creates a mapping of data types to dataset numbers.
        """
        datakeys = list(file[datasetpath].keys())
        if len(datakeys) > 0:
            dpath = datasetpath + self.what_name
            data_path = dict(file[dpath].attrs.items())
            data_type = data_path[self.data_type_name]
            cleaned_data = str(data_type).strip(" b''")
            self.data_path = datasetpath + self.what_name
            self.datatype_dict.update({cleaned_data: datanum})

    def _make_hdf_format(self, dpath):
        """
        Derives a structured path for HDF data extraction.
        """
        split_path = dpath.split('/')
        split_path[-1] = self.data_name
        self.hdf_inner_path = [''.join(char for char in part if char.isalpha()) for part in split_path]

    def _make_params_dict(self):
        """
        Initializes the data dictionary with keys for each available data type.
        """
        self.data_dict = {key: [] for key in self.datatype_dict.keys()}

    @staticmethod
    def _hdf_data_sorter(keys):
        """
        Sorts dataset keys based on numerical components in their names.
        """
        match = re.search(r'(\d+)$', keys)
        return int(match.group(1)) if match else 111

    def reset_elev(self, file):
        self.elev_dict = {}
        self.set_hdf_format(file)

    def get_real_elevs(self, start, end):
        real_elevations = [key for key, elev in self.elev_dict.items() if start <= key <= end]
        return real_elevations

    def get_bin_res(self, elevation):
        with h5py.File(self.hdf_path) as f:
            datatype_elev = self.elev_dict[elevation]
            bin_res = f[self.hdf_inner_path[0] + str(datatype_elev) + self.where_name].attrs[self.range_resolution_name]
        return bin_res

    def _check_selected_real_elevations(self, start, end):
        """
        Determines the valid range of elevations based on the elevation dictionary.
        """
        if start in self.elev_dict and end in self.elev_dict:
            return start, end
        else:
            if start < list(self.elev_dict)[0]:
                start = list(self.elev_dict)[0]
            else:
                start = self.elev_dict[start]
            if end > list(self.elev_dict)[-1]:
                end = list(self.elev_dict)[-1]
            else:
                end = list(self.elev_dict)[-1]
            return start, end

    def _update_datalist(self, start, end, args):
        """
        Updates the data dictionary with extracted values from the HDF file.
        """
        for i in range(int(start), int(end+1)):
            for arg in args:
                data_name = self.get_data_name(arg)
                if data_name:
                    with h5py.File(self.hdf_path, "r") as f:
                        elev = f"{self.hdf_inner_path[0]}{self.elev_dict[start]}"
                        if elev in f:
                            data = self._extract_data_list(f, elev, data_name)
                            date_time = self.get_date_time(f, elev)
                            self.data_dict[data_name].append([round(i), data, data.shape, date_time])
                        else:
                            elev = "dataset1"
                            data = self._extract_data_list(f, elev, data_name)
                            data[:] = np.nan
                            date_time = self.get_date_time(f, elev)
                            self.data_dict[data_name].append([round(i), data, data.shape, date_time])

    def get_data_name(self, arg):
        """
        Matches and returns a data type name from the dictionary based on a partial string.
        """
        for string in self.datatype_dict.keys():
            if string.startswith(arg):
                return string
        return None

    def _extract_data_list(self, f, elev, arg):
        """
        Extracts and processes data from the HDF file, applying gain and offset if needed.
        """
        datap = f"{self.hdf_inner_path[1]}{self.datatype_dict[arg]}"
        gain = f[elev + "/" + datap + "/" + self.what_name].attrs[self.gain_name]
        offset = f[elev + "/" + datap + "/" + self.what_name].attrs[self.offset_name]
        nparray = np.asarray(f[elev + "/" + datap + "/" + self.data_name]).astype(float)
        nparray[nparray == 0] = np.nan
        return gain * nparray + offset

    def _clear_dict(self):
        """
        Clears the data dictionary.
        """
        for key in self.data_dict:
            self.data_dict[key].clear()

    @property
    def get_radar_location(self):
        """
        Returns the radar site's location (latitude, longitude, height).
        """
        return self.lat, self.lon, self.height

    def get_date_time(self, f, elevation):
        """
        Extracts and formats the date and time of a dataset.
        """
        if isinstance(f, str):
            f = h5py.File(self.hdf_path + f, "r")
            elevation = f"{self.hdf_inner_path[0]}{self.elev_dict[elevation]}"
        if elevation in f:
            attrs = f[elevation + self.what_name].attrs
            volume_date = str(attrs[self.start_date_name]).strip(" b''")
            volume_time = str(attrs[self.start_time_name]).strip(" b''")
            return datetime.strptime(volume_date + ' ' + volume_time, '%Y%m%d %H%M%S')
        else:
            elevation = "dataset3"
            attrs = f[elevation + self.what_name].attrs
            volume_date = str(attrs[self.start_date_name]).strip(" b''")
            volume_time = str(attrs[self.start_time_name]).strip(" b''")
            return datetime.strptime(volume_date + ' ' + volume_time, '%Y%m%d %H%M%S')

    def _init_dicts(self):
        self.data_dict = {}
        self.elev_dict = {}
        self.datatype_dict = {}
        self.hdf_inner_path = []

    def _init_named_params(self):
        """
        Initializes attribute names for HDF data structures.
        """
        self.how_name = '/how'
        self.lat_name = 'lat'
        self.lon_name = 'lon'
        self.height_name = 'height'
        self.azimuth_aperture_name = 'beamwH'
        self.number_of_bins_name = 'nbins'
        self.range_resolution_name = 'rscale'
        self.elevation_name = 'elangle'
        self.data_type_name = 'quantity'
        self.data_name = 'data'
        self.gain_name = 'gain'
        self.offset_name = 'offset'
        self.what_name = '/what'
        self.where_name = '/where'
        self.start_date_name = 'startdate'
        self.start_time_name = 'starttime'
