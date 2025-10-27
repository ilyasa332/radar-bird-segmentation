# Radar-bird-segmentation

**UNet-based segmentation model for detecting migratory bird flocks in weather radar data.**  
Inspired by the work of **[Schekler et al. (2023)](https://doi.org/10.1111/2041-210X.14161)**, this implementation provides a practical, configurable training pipeline with architecture and training improvements adapted for experimentation and deployment.

## Installation

This project was developed and tested with **Python 3.9.12** using **Conda**.

### 1. Create and activate the environment

```bash
conda create -n radar-bird python=3.9.12
conda activate radar-bird
```

### 2. Install dependencies

```bash
pip install tensorflow==2.10.0 tensorflow-addons==0.22.0 numpy pandas opencv-python matplotlib tqdm
```

## Quick Start

A sample dataset and example folder structure are included in the `data_sample/` directory.

### 1. Generate npy files

Use the script `hdf_to_im.py` to convert HDF files into `.npy`.

### 2. Start Training

Once the dataset is ready, configure your experiment YAML (e.g., cfg/exp1.yaml) and start training:

```bash
python train.py --config cfg/exp1.yaml
```

Another option is to override any config value from the CLI:

```bash
python train.py \
  --config cfg/exp1.yaml \
  --epochs 40 --batch_size 16 \
  --optimizer rmsprop --lr 5e-5 --momentum 0.9 \
  --val_split_ratio 0.2 --random_sample False \
  --model_depth 5 --model_filters 64
```

### 3. Outputs

All training outputs (logs, checkpoints, etc.) will be saved in `data/training/`.

Common flags:
- `--train_val_dir`, `--test_dir`
- `--epochs`, `--batch_size`, `--name`
- `--optimizer` (`rmsprop` or `adam`), `--lr`, `--momentum`
- `--loss` (default: `binary_crossentropy`)
- `--metrics_threshold` (default: `0.2`)
- `--val_split_ratio` (default: `0.1`)
- `--model_input_size`, `--model_depth`, `--model_filters`

> The training script will:
> 1) build datasets from `train_val_dir`
> 2) split into train/val (by day or chunks)
> 3) construct UNet per `model_settings`
> 4) compile with selected optimizer/loss/metrics
> 5) train with callbacks/logging
> 6) save to `model_save_dir`

## Evaluation & Inference

- Validation happens automatically from the configured split.
- For test-time evaluation (if `test_dir` is set), the script will iterate over it similarly to train/val.
- Inference helper functions live in `utils/` / `model/` (see code). A CLI wrapper will be added later.

## Planned enhancements

- [ ] Add `requirements.txt` with pinned versions
- [ ] Add inference CLI wrapper
- [ ] Post experiment results + images
- [ ] Include scripts for video creation

## Acknowledgements & Prior Work

This project was developed with awareness of the original implementation: [UNET-flocks-detection repository](https://github.com/Inbal-Schekler/UNET-flocks-detection).

While that repository explored a similar problem space, the implementation here introduces a different architecture, data preparation, configuration system, and training strategy aimed at improving extensibility and deployment readiness.

## License

This project is licensed under the **MIT License**. See `LICENSE` for details.
