import glob
import math
import os

import numpy as np
import pandas as pd

from utils.parsing_utils import extract_type, extract_time, extract_site


def split_data(image_paths, label_paths, split_ratio=0.1, random_state=42, debug=False, random_sample=False):
    """
        Split image/label paths into train/val sets.

        - For type 'flocks': select validation by full days.
        - For other types: select shuffled consecutive chunks (default size 20).
    """
    def _sample_val_by_day(g: pd.DataFrame) -> pd.DataFrame:
        total = len(g)
        target = math.ceil(split_ratio * total)
        # how many samples each day has
        day_counts = g.groupby('day').size()
        days = day_counts.index.tolist()
        rng.shuffle(days)
        cum = 0
        picked = []
        for d in days:
            picked.append(d)
            cum += day_counts[d]
            if cum >= target:
                break
        return g[g['day'].isin(picked)]

    def _sample_val_by_chunks(g: pd.DataFrame, chunk_size: int = 20) -> pd.DataFrame:
        total = len(g)
        target = math.ceil(split_ratio * total)
        target_chunks = max(1, math.ceil(target / chunk_size))

        starts = list(range(0, total, chunk_size))
        rng.shuffle(starts)
        picked = set()
        for s in starts[:target_chunks]:
            e = min(s + chunk_size, total)
            picked.update(range(s, e))
        return g.iloc[sorted(picked)]

    def _sample_val_random(g: pd.DataFrame) -> pd.DataFrame:
        total = len(g)
        target = math.ceil(split_ratio * total)
        idx = np.arange(total)
        rng.shuffle(idx)
        picked = idx[:target]
        return g.iloc[sorted(picked)]

    # Build combined dataframe
    df = merge_paths_to_df(image_paths, label_paths)
    df = df.sort_values(['site', 'type', 'time'], kind='mergesort').reset_index(drop=True)

    # a single RNG so each group gets a fresh shuffle
    rng = np.random.RandomState(random_state)

    # Build validation per group
    val_parts = []
    for (site, typ), g in df.groupby(['site', 'type'], group_keys=False):
        if random_sample:
            val_g = _sample_val_random(g)
        elif str(typ).lower() == 'flocks':
            val_g = _sample_val_by_day(g)
        else:
            val_g = _sample_val_by_chunks(g, chunk_size=20)
        val_parts.append(val_g)

    val_df = pd.concat(val_parts, axis=0).sort_index()
    train_df = df.drop(val_df.index)

    if debug:
        val_df = val_df.iloc[:6]
        train_df = train_df.iloc[:6]

    print("The split of the dataset per group:")
    print_val_ratio(df, train_df, val_df)

    train_paths = {
        'image_paths': train_df['image_paths'].tolist(),
        'label_paths': train_df['label_paths'].dropna().tolist(),
    }
    val_paths = {
        'image_paths': val_df['image_paths'].tolist(),
        'label_paths': val_df['label_paths'].dropna().tolist(),
    }

    return train_paths, val_paths


def print_val_ratio(df, train_df, val_df):
    # Counts in each split
    orig_counts = df.groupby(['site', 'type']).size().rename('orig')
    train_counts = train_df.groupby(['site', 'type']).size().rename('train')
    val_counts = val_df.groupby(['site', 'type']).size().rename('val')

    # Combine and fill missing groups with 0
    counts = pd.concat([orig_counts, train_counts, val_counts], axis=1).fillna(0).astype(int)

    # Compute val/train ratio and val fraction of orig
    counts['val_fraction'] = counts['val'] / counts['orig']

    print(counts.reset_index())


def merge_paths_to_df(image_paths: list[str], label_paths: list[str]):
    # Build DataFrames
    images_df = pd.DataFrame({'path': image_paths})
    labels_df = pd.DataFrame({'path': label_paths})

    images_df['type'] = images_df['path'].apply(extract_type)

    # Extract time and site
    for df in (images_df, labels_df):
        df['time'] = df['path'].apply(lambda p: extract_time(p))
        df['site'] = df['path'].apply(extract_site)

    # Merge on time+site
    df = images_df.merge(
        labels_df.rename(columns={'path': 'label_paths'}),
        on=['time', 'site'],
        how='left'
    ).rename(columns={'path': 'image_paths'})

    # Sort and group
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values(['site', 'time'])

    df['day'] = df['time'].dt.date

    return df


def get_data_paths(data_dir, im_ext='images', lbl_ext='labels'):
    if data_dir is None:
        return {'image_paths': [], 'label_paths': []}
    images_wildcard = os.path.join(data_dir, im_ext) + '/*.npy'
    labels_wildcard = os.path.join(data_dir, lbl_ext) + '/*_label.png'
    image_paths = glob.glob(images_wildcard)
    label_paths = glob.glob(labels_wildcard)
    return {'image_paths': image_paths, 'label_paths': label_paths}
