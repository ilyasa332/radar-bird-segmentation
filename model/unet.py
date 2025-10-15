import tensorflow as tf
import tensorflow_addons as tfa


K = tf.keras
L = K.layers


def UNet(input_size, filters, depth, gn_flag, gn_groups, prev_im_num):
    def norm(x):
        if gn_flag:
            return tfa.layers.GroupNormalization(groups=gn_groups, axis=-1)(x)
        return L.BatchNormalization()(x)

    def conv_block(x, f):
        x = L.Conv2D(f, 3, padding='same', kernel_initializer=tf.keras.initializers.HeNormal())(x)
        x = norm(x)
        x = L.Activation("relu")(x)
        return x

    def double_conv_block(x, f):
        x = conv_block(x, f)
        x = conv_block(x, f)
        return x

    def upsample_concat(x, f, skip):
        x = L.Conv2DTranspose(f, 2, strides=(2, 2), padding='same')(x)
        x = L.Concatenate(axis=-1)([x, skip])
        return x

    # Input channels should be number of images - current image + previous images
    x = L.Input((input_size, input_size, prev_im_num + 1))
    inputs = x

    # Down-sampling filters including bottleneck and up-sampling filters
    f_down = [filters * (2 ** i) for i in range(depth + 1)]
    f_up = f_down[:-1][::-1]

    # Down-sampling
    skips = []
    for f in f_down[:-1]:
        x = double_conv_block(x, f)
        skips.append(x)
        x = L.MaxPooling2D()(x)

    # Bottleneck
    x = double_conv_block(x, f_down[-1])

    # Up-sampling
    for f, skip in zip(f_up, skips[::-1]):
        x = upsample_concat(x, f, skip)
        x = double_conv_block(x, f)

    # Classification
    outputs = L.Conv2D(1, 1, activation='sigmoid')(x)

    # Model creation
    model = K.Model(inputs=[inputs], outputs=[outputs])

    return model

