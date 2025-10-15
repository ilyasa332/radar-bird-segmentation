import pandas as pd
import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow.experimental import numpy as tnp

from utils.data_utils import merge_paths_to_df


def prepare_dataset_df(image_paths, label_paths, prev_im_num, batch_size):

    df = create_dataset_df(image_paths, label_paths, prev_im_num=prev_im_num)
    dataset_len = len(df)
    print(f"Found a total of {dataset_len} pairs of input-labels.")

    num_batches = dataset_len // batch_size
    trimmed_len = num_batches * batch_size
    print(f"Using {trimmed_len} pairs of input-labels without last residue of batch\n")

    df = df.iloc[:trimmed_len]

    if batch_size > len(df):
        raise ValueError("Batch size is greater than dataset length. Decrease batch size or add data.")

    return df, trimmed_len, num_batches


def create_dataset_df(image_paths: list[str], label_paths: list[str],
                      prev_im_num: int = 2, delta: str = '7min') -> pd.DataFrame:
    df = merge_paths_to_df(image_paths, label_paths)
    g = df.groupby('site')

    # Add N previous images
    delta = pd.Timedelta(delta)
    for i in range(1, prev_im_num + 1):
        df[f'img_prev{i}'] = g['image_paths'].shift(i)
        df[f't_prev{i}'] = g['time'].shift(i)

        # Invalidate if time gap too large
        mask = (df['time'] - df[f't_prev{i}']) <= (delta * i)
        df.loc[~mask, f'img_prev{i}'] = pd.NA

    # Clean up
    df = df.drop(columns=[f't_prev{i}' for i in range(1, prev_im_num + 1)])

    # Drop rows missing any of the prev images
    prev_cols = [f'img_prev{i}' for i in range(1, prev_im_num + 1)]
    return df.dropna(subset=prev_cols).reset_index(drop=True)


@tf.function
def augment_example(x, y, flipud=0.0, fliplr=0.0, rotate=False, flip_rot=0.0, rot_ang=22.0, viridis=False, gaus_blur=0.0):
    def apply_flip(x, y, prob, axis):
        if tf.random.uniform(()) < tf.cast(prob, tf.float32):
            x = tf.reverse(x, axis=[axis])
            y = tf.reverse(y, axis=[axis])
        return x, y

    def apply_rot(x, y):
        # Cast parameter to float32
        rot_ang_32 = tf.cast(rot_ang, tf.float32)

        # Choose angle range either around 180 (upside-down) or around 0
        if tf.random.uniform(()) < tf.cast(flip_rot, tf.float32):
            min_deg, max_deg = 180.0 - rot_ang_32, 180.0 + rot_ang_32  # Around 180
        else:
            min_deg, max_deg = -rot_ang_32, rot_ang_32  # Around 0

        # Sample angle in radians
        angle = tf.random.uniform((), min_deg, max_deg, dtype=tf.float32) * (tnp.pi / 180.0)

        # Apply rotation
        fill_value = 0.5 if viridis else 0.0
        x = tf.cast(tfa.image.rotate(x, angle, fill_value=fill_value), tf.float32)
        y = tf.cast(tfa.image.rotate(y, angle, fill_value=fill_value), tf.float32)

        return x, y

    def apply_gaus_blur(x, y, filter_shape=3, sigma=1.0):
        if tf.random.uniform([]) < tf.cast(gaus_blur, tf.float32):
            x = tfa.image.gaussian_filter2d(x, filter_shape=filter_shape, sigma=sigma)
        return x, y

    # Flip vertically
    x, y = apply_flip(x, y, flipud, 0)
    # Flip horizontally
    x, y = apply_flip(x, y, fliplr, 1)

    # Rotation augmentation
    if rotate:
        x, y = apply_rot(x, y)

    # Gaussian blur
    x, y = apply_gaus_blur(x, y)

    # Adjust clipping if RGB image
    min_clip = 0.0 if viridis else -1.0

    return tf.clip_by_value(x, min_clip, 1.0), tf.where(y != 0, 1, 0)


def extract_patches(x, y, patch_size, stride):
    def _extract_single(tensor):
        patches = tf.image.extract_patches(
            images=tf.expand_dims(tensor, axis=0),  # Add batch dimension
            sizes=[1, patch_size, patch_size, 1],
            strides=[1, stride, stride, 1],
            rates=[1, 1, 1, 1],
            padding='VALID'
        )
        return tf.reshape(patches, (-1, patch_size, patch_size, tf.shape(tensor)[-1]))

    x_patches = _extract_single(x)
    y_patches = _extract_single(y)

    return tf.data.Dataset.from_tensor_slices((x_patches, y_patches))
