import tensorflow as tf

from model.unet import UNet
from utils.metrics import CustomBinaryIoU, DilatedRecall, DilatedPrecision, CertainFalsePredPerFrame


def set_model(model_settings):
    model = UNet(**model_settings)
    return model


def set_optimizer(optimizer_name, lr, momentum, default_lr=1e-3, default_mom=0.0):
    if optimizer_name == 'adam':
        return tf.keras.optimizers.Adam(learning_rate=lr or default_lr)
    elif optimizer_name == 'rmsprop':
        return tf.keras.optimizers.RMSprop(
            learning_rate=lr or default_lr,
            momentum=momentum or default_mom
        )
    else:
        raise ValueError("Wrong optimizer name")


def set_loss(loss_name):
    if loss_name == 'binary_crossentropy':
        return loss_name
    else:
        raise ValueError("Wrong loss name")


def set_metrics(model_threshold):
    return [tf.keras.metrics.AUC(),
            CustomBinaryIoU(threshold=model_threshold),
            tf.keras.metrics.Recall(thresholds=model_threshold),
            tf.keras.metrics.Precision(thresholds=model_threshold),
            DilatedRecall(threshold=model_threshold),
            DilatedPrecision(threshold=model_threshold),
            CertainFalsePredPerFrame(threshold=model_threshold)]
