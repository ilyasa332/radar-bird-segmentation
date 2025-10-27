import os
import re
from datetime import datetime
from pathlib import Path


def extract_type(path):
    """Get the filename without extension, split on '_' and return the second token"""
    return Path(path).stem.split('_', 2)[1]


def extract_site(path):
    """Get the filename without extension, split on '_' and return the first token"""
    return Path(path).stem.split('_', 1)[0]


def extract_time(file: str):
    if not isinstance(file, str):  # Check if 'file' is a valid string
        return None
    match = re.search(r'(\d{8}(.?)\d{6})', os.path.basename(file))
    time_str = match.group(0)
    middle = match.group(2)
    if time_str is not None:
        return datetime.strptime(time_str, f"%Y%m%d{middle}%H%M%S")


def create_file_path(path, output_dir, site, suffix='', ext='npy', group_name=None):
    name = os.path.basename(path)
    time = extract_time(name).strftime("%Y%m%d-%H%M%S")
    if group_name is None:
        new_name = f"{site}_{time}{suffix}.{ext}"
    else:
        new_name = f"{site}_{group_name}_{time}{suffix}.{ext}"
    return os.path.join(output_dir, new_name)
