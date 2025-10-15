import cv2
import matplotlib.pyplot as plt
import numpy as np

from datasets.dataset_utils import *


# Precomputed viridis colormap lookup table (256 x RGB)
VIRIDIS_LUT = tf.constant(
    plt.cm.viridis(np.linspace(0, 1, 256))[:, :3],
    dtype=tf.float32
)


class BirdsDataset:
    def __init__(self, image_paths,
                 label_paths,
                 cfg,
                 train_flag=False,
                 debug=False):
        # Set paths
        self.image_paths = image_paths
        self.label_paths = label_paths
        print(f"Found a total of {len(self.image_paths)} images and {len(self.label_paths)} labels.")

        # Flag if the dataset is training dataset or evaluation dataset
        self.train_flag = train_flag

        # Config dict
        self.cfg = cfg

        self.dataset_df, self.dataset_len, self.num_batches = prepare_dataset_df(
            self.image_paths, self.label_paths, cfg['model_settings']['prev_im_num'], cfg['batch_size']
        )

        # Shape of input to model
        self.input_size = (cfg['model_settings']['input_size'], cfg['model_settings']['input_size'])
        self.image_size = (cfg['image_size'], cfg['image_size'])
        self.label_size = (cfg['label_size'], cfg['label_size'])

        # Debugging flag
        self.debug = debug

        # Create the tensorflow dataset
        self.bird_ds = self.gen_dataset()

    def gen_dataset(self):
        ds = tf.data.Dataset.from_generator(
            self.df_to_tensor_gen,
            output_signature=(
                tf.TensorSpec(shape=(self.image_size[0], self.image_size[1], 1 + self.cfg['model_settings']['prev_im_num']), dtype=tf.float32),
                tf.TensorSpec(shape=(self.label_size[0], self.label_size[1], 1), dtype=tf.float32),
            )
        )

        if self.cfg['patch_dataset']:
            ds = ds.flat_map(lambda x, y: extract_patches(x, y, patch_size=self.cfg['patch_size'], stride=self.cfg['patch_stride']))

        # Preprocess the dataset
        ds = ds.map(self.preprocess_ds, num_parallel_calls=tf.data.experimental.AUTOTUNE)

        if not self.debug:
            # Cache the dataset
            ds = ds.cache()

        if self.train_flag:
            # Shuffle the training data
            ds = ds.shuffle(buffer_size=self.dataset_len)
            # Apply augmentation to the training dataset
            ds = ds.map(lambda x, y: augment_example(x, y, viridis=self.cfg['viridis'], **self.cfg["transforms"]),
                        num_parallel_calls=tf.data.experimental.AUTOTUNE)

        # Batch the data
        ds = ds.batch(self.cfg['batch_size'])

        # Makes the dataset able to prefetch future files to improve performance
        ds = ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

        return ds

    def preprocess_ds(self, item, label):
        def _preprocess_item(item):
            weight = tf.cast(tf.math.is_finite(item), tf.float32)

            v = tf.where(weight > 0, item, 0.0)
            v = tf.clip_by_value(v, -self.cfg['v_max'], self.cfg['v_max']) / self.cfg['v_max']

            if self.cfg['viridis']:
                v_norm = (v + 1.0) * 0.5
                bins = tf.cast(v_norm * 255.0, tf.int32)
                rgb = tf.gather(VIRIDIS_LUT, bins)
                mask3 = tf.tile(weight[..., None] == 0, [1, 1, 1, 3])
                gray = tf.constant([0.5, 0.5, 0.5], dtype=tf.float32)
                rgb_grayified = tf.where(mask3, gray, rgb)

                slices = tf.unstack(rgb_grayified, axis=2)
                v = tf.concat(slices, axis=-1)

            v = tf.image.resize(v, self.input_size, method='bilinear')

            v = tf.clip_by_value(v, -1.0, 1.0)

            return v

        def _preprocess_label(label):
            lbl = tf.where(label != 0, 1., 0.)
            lbl = tf.image.resize(lbl, self.input_size, method='bilinear')
            lbl = tf.where(lbl != 0, 1., 0.)
            return lbl

        return _preprocess_item(item), _preprocess_label(label)

    def _load_item(self, row):
        # Take previous image paths from row
        prev_im_paths = row.filter(like='img_prev')
        # Create list of image paths to load
        im_paths = [row['image_paths']] + prev_im_paths.tolist()
        # Load from paths
        imgs = [np.load(path) for path in im_paths]
        return np.dstack(imgs)

    def _load_label(self, row):
        if pd.isna(row['label_paths']):
            return np.zeros(self.label_size, dtype=np.float32)[..., None]
        label = np.float32(cv2.imread(row['label_paths'], cv2.IMREAD_UNCHANGED))
        if len(label.shape) > 2:
            label_max = np.max(label[..., :3], axis=-1)
            label = np.where(label[..., 3] == 0, 1.0, label_max)
        return label[..., None]

    def df_to_tensor_gen(self):
        for _, row in self.dataset_df.iterrows():
            item = self._load_item(row)
            label = self._load_label(row)
            yield item, label
