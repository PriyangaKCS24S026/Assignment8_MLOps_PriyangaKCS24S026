"""
Prediction script for the handwriting recognition model.

This script:
 - Loads a trained model from MLflow using mlflow.pyfunc.load_model.
 - Reads an input image, encodes it as base64, and passes it to the model.
 - The model wrapper is expected to decode the image, run inference, and return the extracted text.
"""

import argparse
import base64
import os
import sys
import mlflow
from PIL import Image
import numpy as np
import tensorflow as tf
import keras
from keras.models import load_model
from keras.saving import register_keras_serializable
from keras import ops

# --- Custom CTCLayer with updated get_config ---

@register_keras_serializable(package="Custom")
class CTCLayer(keras.layers.Layer):
    def __init__(self, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.loss_fn = tf.keras.backend.ctc_batch_cost

    def call(self, y_true, y_pred):
        batch_len = ops.cast(ops.shape(y_true)[0], dtype="int64")
        input_length = ops.cast(ops.shape(y_pred)[1], dtype="int64")
        label_length = ops.cast(ops.shape(y_true)[1], dtype="int64")

        input_length = input_length * ops.ones(shape=(batch_len, 1), dtype="int64")
        label_length = label_length * ops.ones(shape=(batch_len, 1), dtype="int64")
        loss = self.loss_fn(y_true, y_pred, input_length, label_length)
        self.add_loss(loss)
        return y_pred

    def get_config(self):
         return {}

# --- End Custom CTCLayer ---

def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict handwritten text from an input image using an MLflow model."
    )
    parser.add_argument(
        "--model-uri",
        type=str,
        required=True,
        help="URI of the model in MLflow (e.g. 'models:/handwriting_recognition_model/4' or your custom model path)"
    )
    parser.add_argument(
        "--image-path",
        type=str,
        required=True,
        help="Path to the input image file"
    )
    return parser.parse_args()

def load_image_and_encode(image_path):
    """
    Load the image from disk and encode it as a base64 string.
    """
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' does not exist.")
        sys.exit(1)
    try:
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
            return encoded_string
    except Exception as e:
        print(f"Error processing image: {e}")
        sys.exit(1)

def main():
    args = parse_args()
    print(f"Loading model from: {args.model_uri}")
    
    try:
        # Load the model using MLflow's pyfunc interface.
        model = mlflow.pyfunc.load_model(args.model_uri)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Preprocess the input image: load and encode it as base64.
    encoded_image = load_image_and_encode(args.image_path)
    # Prepare input in the format expected by your model wrapper.
    input_data = {"b64": encoded_image}
    
    try:
        # Call the model's predict method.
        prediction = model.predict(input_data)
    except Exception as e:
        print(f"Error during prediction: {e}")
        sys.exit(1)
    
    # Expecting prediction to be a list; check the type and decode if necessary.
    predicted_text = prediction[0]
    if isinstance(predicted_text, bytes):
        predicted_text = predicted_text.decode("utf-8")
    
    print("\nPrediction Results:")
    print("-" * 30)
    print(f"Predicted Text: {predicted_text}")
    print("-" * 30)

if __name__ == "__main__":
    main()
