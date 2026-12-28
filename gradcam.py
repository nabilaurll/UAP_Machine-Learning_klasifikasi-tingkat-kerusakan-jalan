import numpy as np
import tensorflow as tf
import cv2

# Cache agar extractor tidak dibangun ulang setiap request
_EXTRACTOR_CACHE = {}


def _get_cached_extractor(model):
    model_id = id(model)
    if model_id in _EXTRACTOR_CACHE:
        return _EXTRACTOR_CACHE[model_id]

    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                    last_conv_layer = layer.get_layer(sub_layer.name)
                    backbone_extractor = tf.keras.Model(
                        inputs=layer.inputs,
                        outputs=[last_conv_layer.output, layer.output]
                    )
                    # Pisahkan layer sebelum backbone (pre_layers) dan sesudah backbone (head_layers)
                    pre_layers = model.layers[:idx]
                    head_layers = model.layers[idx + 1:]
                    _EXTRACTOR_CACHE[model_id] = (pre_layers, backbone_extractor, head_layers)
                    return _EXTRACTOR_CACHE[model_id]

    raise ValueError("Tidak dapat menemukan layer Conv2D untuk Grad-CAM.")


def generate_gradcam_overlay(model, img_array_raw, original_rgb_uint8, preprocess_fn=None, class_index=0, alpha=0.45):
    try:
        pre_layers, backbone_extractor, head_layers = _get_cached_extractor(model)

        # Masuk dengan tensor gambar mentah (0 - 255), TANPA preprocess_fn manual
        x = tf.convert_to_tensor(img_array_raw.copy(), dtype=tf.float32)

        with tf.GradientTape() as tape:
            # 1. Jalankan semua layer awal di dalam model terlebih dahulu
            # (InputLayer -> data_augmentation (nonaktif karena training=False) -> preprocess_input)
            for layer in pre_layers:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x, training=False)

            # 2. Masuk ke backbone (ResNet50 / MobileNetV3) & pantau conv_outputs
            conv_outputs, backbone_out = backbone_extractor(x, training=False)
            tape.watch(conv_outputs)

            # 3. Lanjutkan ke head_layers (GlobalAveragePooling -> BatchNorm -> Dropout -> Dense)
            x = backbone_out
            for layer in head_layers:
                x = layer(x, training=False)

            class_channel = x[:, class_index]

        grads = tape.gradient(class_channel, conv_outputs)
        if grads is None:
            return original_rgb_uint8

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        h, w = original_rgb_uint8.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        return cv2.addWeighted(original_rgb_uint8, 1 - alpha, heatmap_rgb, alpha, 0)

    except Exception as e:
        print(f"[Grad-CAM Warning] Gagal membuat heatmap: {e}")
        return original_rgb_uint8