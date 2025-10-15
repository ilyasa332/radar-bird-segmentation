import tensorflow as tf

from datasets.birds_dataset import BirdsDataset
from utils.callbacks import build_callbacks
from utils.config_utils import set_args
from utils.random_seeds import set_random_seed
from utils.tf_utils import configure_gpu_memory_growth


def main():
    args = set_args()

    set_random_seed()

    configure_gpu_memory_growth()

    if args["profile"]:
        tf.profiler.experimental.start(args['log_save_dir'])

    # Set and compile model
    model = args["model"]
    model.compile(optimizer=args["optimizer"],
                  loss=args["loss"],
                  metrics=args["metrics"])
    model.summary()

    # Create Datasets
    train_ds = BirdsDataset(image_paths=args['train_paths']['image_paths'],
                            label_paths=args['train_paths']['label_paths'],
                            cfg=args,
                            train_flag=True)
    val_ds = BirdsDataset(image_paths=args['val_paths']['image_paths'],
                          label_paths=args['val_paths']['label_paths'],
                          cfg=args,
                          train_flag=False)
    if args['test_paths']:
        test_ds = BirdsDataset(image_paths=args['test_paths']['image_paths'],
                               label_paths=args['test_paths']['label_paths'],
                               cfg=args,
                               train_flag=False)
        test_ds_dict = {'test': test_ds.bird_ds}
    else:
        test_ds_dict = None

    # Train
    model.fit(train_ds.bird_ds,
              epochs=args['epochs'],
              validation_data=val_ds.bird_ds,
              callbacks=build_callbacks(test_ds_dict, args, model),
              verbose=1)

    if args['profile']:
        tf.profiler.experimental.stop()

    # Save model
    model.save(args['model_save_dir'])

    # Reset state
    tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()
