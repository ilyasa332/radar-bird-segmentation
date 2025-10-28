import argparse
import os

import yaml
import copy

from model.model_utils import set_model, set_optimizer, set_loss, set_metrics
from utils.data_utils import get_data_paths, split_data

DEFAULT_YAML_PATH = "cfg/default.yaml"


def set_args():
    args = parse_args()

    # Load the default config
    cfg = load_yaml(DEFAULT_YAML_PATH)

    # Load the user config and update the default config
    user_cfg = load_yaml(args.config) if args.config else {}

    # Update parameters from user config and CLI
    update_config_dict(cfg, user_cfg)
    update_config_args(cfg, args)

    # Update args
    cfg['model_save_dir'] = os.path.join(cfg['model_save_dir'], cfg['name'])
    os.makedirs(cfg['model_save_dir'], exist_ok=True)
    cfg['log_save_dir'] = os.path.join(cfg['log_save_dir'], cfg['name'])
    os.makedirs(cfg['log_save_dir'], exist_ok=True)

    cfg['train_val_paths'] = get_data_paths(cfg['train_val_dir'])
    cfg['test_paths'] = get_data_paths(cfg['test_dir'])

    cfg['train_paths'], cfg['val_paths'] = split_data(cfg['train_val_paths']['image_paths'],
                                                      cfg['train_val_paths']['label_paths'],
                                                      debug=cfg['debug'], split_ratio=cfg['val_split_ratio'],
                                                      random_sample=cfg['random_sample'],
                                                      random_state=cfg['split_seed'])

    cfg['model'] = set_model(cfg['model_settings'])
    cfg['optimizer'] = set_optimizer(cfg['optimizer'], cfg["lr"], cfg["momentum"])
    cfg['loss'] = set_loss(cfg['loss'])
    cfg['metrics'] = set_metrics(cfg['metrics_threshold'])

    return cfg


def update_config_dict(cfg, new_cfg):
    """Recursively update dict 'cfg' with 'new_cfg' (in-place) and return the updated config."""
    for k, v in new_cfg.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            update_config_dict(cfg[k], v)
        else:
            cfg[k] = copy.deepcopy(v)
    return cfg


def update_config_args(cfg, args):
    if args.train_val_dir is not None: cfg["train_val_dir"] = args.train_val_dir
    if args.test_dir is not None: cfg["test_dir"] = args.test_dir

    if args.log_save_dir is not None: cfg["log_save_dir"] = args.log_save_dir
    if args.model_save_dir is not None: cfg["model_save_dir"] = args.model_save_dir

    if args.image_size is not None: cfg["image_size"] = args.image_size
    if args.label_size is not None: cfg["label_size"] = args.label_size
    if args.viridis is not None: cfg["viridis"] = args.viridis
    if args.v_max is not None: cfg["v_max"] = args.v_max
    if args.patch_dataset is not None: cfg["patch_dataset"] = args.patch_dataset
    if args.patch_size is not None: cfg["patch_size"] = args.patch_size
    if args.patch_stride is not None: cfg["patch_stride"] = args.patch_stride

    if args.flipud is not None: cfg["transforms"]["flipud"] = args.flipud
    if args.fliplr is not None: cfg["transforms"]["fliplr"] = args.fliplr
    if args.rotate is not None: cfg["transforms"]["rotate"] = args.rotate
    if args.flip_rot is not None: cfg["transforms"]["flip_rot"] = args.flip_rot
    if args.rot_ang is not None: cfg["transforms"]["rot_ang"] = args.rot_ang
    if args.gaus_blur is not None: cfg["transforms"]["gaus_blur"] = args.gaus_blur
    if args.split_seed is not None: cfg["split_seed"] = args.split_seed

    if args.epochs is not None: cfg["epochs"] = args.epochs
    if args.batch_size is not None: cfg["batch_size"] = args.batch_size
    if args.name is not None: cfg["name"] = args.name
    if args.profile is not None: cfg["profile"] = args.profile
    if args.optimizer is not None: cfg["optimizer"] = args.optimizer
    if args.lr is not None: cfg["lr"] = args.lr
    if args.momentum is not None: cfg["momentum"] = args.momentum
    if args.loss is not None: cfg["loss"] = args.loss
    if args.metrics_threshold is not None: cfg["metrics_threshold"] = args.metrics_threshold
    if args.debug is not None: cfg["debug"] = args.debug
    if args.random_sample is not None: cfg["random_sample"] = args.random_sample
    if args.val_split_ratio is not None: cfg["val_split_ratio"] = args.val_split_ratio

    if args.model_input_size is not None: cfg["model_settings"]["input_size"] = args.model_input_size
    if args.model_filters is not None: cfg["model_settings"]["filters"] = args.model_filters
    if args.model_depth is not None: cfg["model_settings"]["depth"] = args.model_depth
    if args.model_gn_flag is not None: cfg["model_settings"]["gn_flag"] = args.model_gn_flag
    if args.model_gn_groups is not None: cfg["model_settings"]["gn_groups"] = args.model_gn_groups
    if args.model_prev_im_num is not None: cfg["model_settings"]["prev_im_num"] = args.model_prev_im_num


def parse_args():
    p = argparse.ArgumentParser()

    # YAML path
    p.add_argument("--config", type=str)

    # Data flags
    p.add_argument("--train_val_dir", type=str)
    p.add_argument("--test_dir", type=str)

    # Output flags
    p.add_argument("--log_save_dir", type=str)
    p.add_argument("--model_save_dir", type=str)

    # Data settings
    p.add_argument("--image_size", type=int)
    p.add_argument("--label_size", type=int)
    p.add_argument("--viridis", type=float)
    p.add_argument("--v_max", type=float)
    p.add_argument("--patch_dataset", type=lambda x: x.lower() == "true")
    p.add_argument("--patch_size", type=int)
    p.add_argument("--patch_stride", type=int)
    p.add_argument("--split_seed", type=int)

    # Transform flags
    p.add_argument("--flipud", type=float)
    p.add_argument("--fliplr", type=float)
    p.add_argument("--rotate", type=lambda x: x.lower() == "true")
    p.add_argument("--flip_rot", type=float)
    p.add_argument("--rot_ang", type=float)
    p.add_argument("--gaus_blur", type=float)

    # Training flags
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--name", type=str)
    p.add_argument("--profile", type=str)
    p.add_argument("--optimizer", type=str, choices=["adam", "rmsprop"])
    p.add_argument("--lr", type=float)
    p.add_argument("--momentum", type=float)
    p.add_argument("--loss", type=str, choices=["binary_crossentropy"])
    p.add_argument("--metrics_threshold", type=float)
    p.add_argument("--debug", type=lambda x: x.lower() == "true")
    p.add_argument("--random_sample", type=lambda x: x.lower() == "true")
    p.add_argument("--val_split_ratio", type=lambda x: x.lower() == "true")

    # Model flags
    p.add_argument("--model_input_size", type=int)
    p.add_argument("--model_filters", type=int)
    p.add_argument("--model_depth", type=int)
    p.add_argument("--model_gn_flag", type=lambda x: x.lower() == "true")
    p.add_argument("--model_gn_groups", type=int)
    p.add_argument("--model_prev_im_num", type=int)

    return p.parse_args()


def load_yaml(path):
    if not path:
        return {}
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    return data
