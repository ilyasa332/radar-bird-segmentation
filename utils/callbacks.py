import os
import tensorflow as tf
from keras.callbacks import ModelCheckpoint


def build_callbacks(eval_datasets_dict, args, model):
    # Set saving weights
    filepath = os.path.join(args['model_save_dir'], args['name'] + '.epoch{epoch:02d}.hdf5')
    checkpointer = ModelCheckpoint(filepath=filepath, verbose=0, save_best_only=False, save_weights_only=True)

    # TensorBoard logging
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=args['log_save_dir'], histogram_freq=1)

    # Collect callbacks
    callbacks = [checkpointer, tensorboard_callback]

    # Add more validation callbacks
    if eval_datasets_dict:
        callbacks.append(MultiDatasetEvaluationMetricsCallback(eval_datasets_dict, args['log_save_dir']))

    return callbacks


class MultiDatasetEvaluationMetricsCallback(tf.keras.callbacks.Callback):
    def __init__(self, datasets_dict, log_dir):
        super().__init__()
        # 'datasets' is a dictionary where keys are dataset names and values are the datasets
        self.datasets_dict = datasets_dict
        self.file_writers = {
            name: tf.summary.create_file_writer(os.path.join(log_dir, name)) for name in datasets_dict.keys()
        }

    def on_epoch_end(self, epoch, logs=None):
        for name, dataset in self.datasets_dict.items():
            # Check if the dataset is empty
            if not dataset:
                continue  # Skip logging if the dataset is empty

            # Compute predictions on the dataset
            results = self.model.evaluate(dataset, verbose=0)
            metrics_names = self.model.metrics_names

            # Log each metric to the appropriate log directory
            with self.file_writers[name].as_default():
                for metric_name, metric_value in zip(metrics_names, results):
                    tf.summary.scalar(f'epoch_{metric_name}', metric_value, step=epoch)
