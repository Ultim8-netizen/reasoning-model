import os
import tensorflowjs as tfjs

def convert_keras_to_tfjs(input_path, output_path):
    """Convert a Keras .keras or .h5 model to TensorFlow.js format."""
    print(f"\n=== Starting conversion ===")
    print(f"Input model: {input_path}")
    print(f"Output dir: {output_path}")

    if not os.path.exists(input_path):
        print(f"❌ ERROR: Input model not found:\n{input_path}")
        return False

    # Ensure the output directory exists
    os.makedirs(output_path, exist_ok=True)

    try:
        tfjs.converters.save_keras_model(
            model=input_path,
            artifacts_dir=output_path
        )
        print(f"✅ SUCCESS: Model converted and saved to:\n{output_path}")
        return True

    except Exception as e:
        print(f"❌ Conversion failed for:\n{input_path}")
        print("Error:", e)
        return False


if __name__ == "__main__":
    BASE_DIR = r"C:\Users\USER\Documents\ReasoningModel"

    # Full paths for models
    crypto_model_path = os.path.join(BASE_DIR, "models", "crypto", "crypto_unified_v1.keras")
    crypto_output_dir = os.path.join(BASE_DIR, "models", "crypto", "crypto_tfjs")

    forex_model_path = os.path.join(BASE_DIR, "models", "forex", "forex_unified_v3.keras")
    forex_output_dir = os.path.join(BASE_DIR, "models", "forex", "forex_tfjs")

    print("===== TensorFlow.js Model Conversion Script =====")

    # Convert Crypto model
    print("\nConverting Crypto model...")
    convert_keras_to_tfjs(crypto_model_path, crypto_output_dir)

    # Convert Forex model
    print("\nConverting Forex model...")
    convert_keras_to_tfjs(forex_model_path, forex_output_dir)

    print("\n===== Conversion Process Complete =====")
