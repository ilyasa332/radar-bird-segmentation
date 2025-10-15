import tensorflow as tf


class CustomBinaryIoU(tf.keras.metrics.Metric):
    def __init__(self, threshold=0.2, name="custom_binary_iou", **kwargs):
        super(CustomBinaryIoU, self).__init__(name=name, **kwargs)
        self.threshold = threshold
        self.intersection = self.add_weight(name="intersection", initializer="zeros")
        self.union = self.add_weight(name="union", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert to binary masks
        y_true_binary = tf.cast(y_true > 0, tf.float32)
        y_pred_binary = tf.cast(y_pred > self.threshold, tf.float32)

        # Flatten the tensors to 1D
        y_true_flat = tf.reshape(y_true_binary, [-1])
        y_pred_flat = tf.reshape(y_pred_binary, [-1])

        # Calculate batch-wise intersection
        intersection = tf.reduce_sum(
            tf.cast(tf.logical_and(tf.equal(y_true_flat, 1), tf.equal(y_pred_flat, 1)), tf.float32))

        # Calculate batch-wise union
        union = tf.reduce_sum(tf.cast(tf.logical_or(tf.equal(y_true_flat, 1), tf.equal(y_pred_flat, 1)), tf.float32))

        # Update total counts of true positives and relevant pixels
        self.intersection.assign_add(intersection)
        self.union.assign_add(union)

    def result(self):
        # Calculate recall from the accumulated true positives and relevant pixels
        return self.intersection / (self.union + tf.keras.backend.epsilon())

    def reset_state(self):
        # Reset accumulated values for a new epoch
        self.intersection.assign(0)
        self.union.assign(0)


class DilatedRecall(tf.keras.metrics.Metric):
    def __init__(self, threshold=0.2, dilation_radius=10, name="dilated_recall", **kwargs):
        super(DilatedRecall, self).__init__(name=name, **kwargs)
        self.threshold = threshold
        self.kernel = self._create_circular_kernel(dilation_radius)
        self.true_positives = self.add_weight(name="true_positives", initializer="zeros")
        self.relevant = self.add_weight(name="relevant", initializer="zeros")

    def _create_circular_kernel(self, radius):
        """Create a circular kernel for dilation."""
        y, x = tf.meshgrid(tf.range(-radius, radius + 1), tf.range(-radius, radius + 1))
        distance = tf.sqrt(tf.cast(x ** 2 + y ** 2, tf.float32))
        circular_kernel = tf.cast(distance <= radius, tf.float32)  # 1 inside the circle, 0 outside
        circular_kernel = tf.expand_dims(circular_kernel, axis=-1)  # Add the channel dimension
        return circular_kernel

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert to binary masks
        y_true_binary = tf.cast(y_true > 0, tf.float32)
        y_pred_binary = tf.cast(y_pred > self.threshold, tf.float32)

        # Dilate the pred mask
        y_pred_dilated = tf.nn.dilation2d(input=y_pred_binary, filters=self.kernel, strides=(1, 1, 1, 1),
                                          padding='SAME', data_format="NHWC", dilations=(1, 1, 1, 1))

        # Normalize values to [0,1]
        y_pred_dilated = tf.where(y_pred_dilated > tf.reduce_min(y_pred_dilated), 1.0, 0.0)

        # Calculate batch-wise True Positives
        true_positives_batch = tf.reduce_sum(y_pred_dilated * y_true_binary)

        # Calculate the number of relevant (true) pixels in the batch
        relevant_batch = tf.reduce_sum(y_true_binary)

        # Update total counts of true positives and relevant pixels
        self.true_positives.assign_add(true_positives_batch)
        self.relevant.assign_add(relevant_batch)

    def result(self):
        # Calculate recall from the accumulated true positives and relevant pixels
        return self.true_positives / (self.relevant + tf.keras.backend.epsilon())

    def reset_state(self):
        # Reset accumulated values for a new epoch
        self.true_positives.assign(0)
        self.relevant.assign(0)


class DilatedPrecision(tf.keras.metrics.Metric):
    def __init__(self, threshold=0.2, dilation_radius=10, name="dilated_precision", **kwargs):
        super(DilatedPrecision, self).__init__(name=name, **kwargs)
        self.threshold = threshold
        self.kernel = self._create_circular_kernel(dilation_radius)
        self.true_positives = self.add_weight(name="true_positives", initializer="zeros")
        self.relevant = self.add_weight(name="relevant", initializer="zeros")

    def _create_circular_kernel(self, radius):
        """Create a circular kernel for dilation."""
        y, x = tf.meshgrid(tf.range(-radius, radius + 1), tf.range(-radius, radius + 1))
        distance = tf.sqrt(tf.cast(x ** 2 + y ** 2, tf.float32))
        circular_kernel = tf.cast(distance <= radius, tf.float32)  # 1 inside the circle, 0 outside
        circular_kernel = tf.expand_dims(circular_kernel, axis=-1)  # Add the channel dimension
        return circular_kernel

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert to binary masks
        y_true_binary = tf.cast(y_true > 0, tf.float32)
        y_pred_binary = tf.cast(y_pred > self.threshold, tf.float32)

        # Dilate the true mask
        y_true_dilated = tf.nn.dilation2d(input=y_true_binary, filters=self.kernel, strides=(1, 1, 1, 1),
                                          padding='SAME', data_format="NHWC", dilations=(1, 1, 1, 1))

        # Normalize values to [0,1]
        y_true_dilated = tf.where(y_true_dilated > tf.reduce_min(y_true_dilated), 1.0, 0.0)

        # Calculate True Positives
        true_positives_batch = tf.reduce_sum(y_pred_binary * y_true_dilated)

        # Calculate the number of relevant (pred) pixels
        relevant_batch = tf.reduce_sum(y_pred_binary)

        # Update total counts of true positives and relevant pixels
        self.true_positives.assign_add(true_positives_batch)
        self.relevant.assign_add(relevant_batch)

    def result(self):
        # Calculate precision from the accumulated true positives and relevant pixels
        return self.true_positives / (self.relevant + tf.keras.backend.epsilon())

    def reset_state(self):
        # Reset accumulated values for a new epoch
        self.true_positives.assign(0)
        self.relevant.assign(0)


class CertainFalsePredPerFrame(tf.keras.metrics.Metric):
    def __init__(self, threshold=0.2, name="certain_false_pred_per_frame", **kwargs):
        super(CertainFalsePredPerFrame, self).__init__(name=name, **kwargs)
        self.threshold = threshold
        self.false_pixels = self.add_weight(name="false_pixels", initializer="zeros")
        self.relevant = self.add_weight(name="relevant", initializer="zeros")
        self.total_empty_labels = self.add_weight(name="total_empty_labels", initializer="zeros")
        self.total_labels = self.add_weight(name="total_labels", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Create a boolean mask where each item is True if all elements are zero
        all_zeros_mask = tf.reduce_all(tf.equal(y_true, 0), axis=[1, 2, 3])

        # Get the indices of items in the batch that are all zeros
        all_zeros_indices = tf.squeeze(tf.where(all_zeros_mask))

        # Take only predictions with no labels
        y_pred_rel = tf.gather(y_pred, all_zeros_indices)

        # Convert to binary masks
        y_pred_binary_rel = tf.cast(y_pred_rel > self.threshold, tf.float32)
        y_pred_binary = tf.cast(y_pred > self.threshold, tf.float32)

        # Calculate True Positives
        false_pixels_batch = tf.reduce_sum(y_pred_binary_rel)

        # Calculate the number of relevant (pred) pixels
        relevant_batch = tf.reduce_sum(y_pred_binary)

        # Update total counts of false alarms and relevant pixels
        self.false_pixels.assign_add(false_pixels_batch)
        self.relevant.assign_add(relevant_batch)
        # Update total labels to weight the false alarms to extend to the whole dataset
        num_empty_labels = tf.size(all_zeros_indices)
        if tf.not_equal(num_empty_labels, 0):
            self.total_empty_labels.assign_add(tf.cast(num_empty_labels, dtype=self.total_empty_labels.dtype))
        self.total_labels.assign_add(tf.cast(tf.shape(y_true)[0], dtype=self.total_labels.dtype))

    def result(self):
        # Calculate precision from the accumulated true positives and relevant pixels
        return self.false_pixels / (self.total_empty_labels + tf.keras.backend.epsilon())

    def reset_state(self):
        # Reset accumulated values for a new epoch
        self.false_pixels.assign(0)
        self.relevant.assign(0)
        self.total_empty_labels.assign(0)
        self.total_labels.assign(0)
