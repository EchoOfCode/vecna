import argparse
import os
import logging
import sys
import time


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from PIL import Image
import numpy as np
import rembg
import torch


sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'TripoSR'))
from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, save_video

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_image(image_path):
    """
    Removes background and preprocesses the image.
    Returns: (image_for_model, image_transparent_rgba)
    """
    logging.info(f"Processing image {image_path}...")
    try:
        input_image = Image.open(image_path).convert("RGB")
        # Rembg integration
        rembg_session = rembg.new_session()
        output_image = rembg.remove(input_image, session=rembg_session)
        
        # Ensure it has alpha channel
        if output_image.mode != 'RGBA':
            output_image = output_image.convert('RGBA')
            
        # Resize foreground to center (required by TripoSR for best results)
        output_image = resize_foreground(output_image, 0.85)

        # Composite onto gray background using numpy like original run.py
        image_np = np.array(output_image).astype(np.float32) / 255.0
        # Alpha blending with gray background (0.5)
        # result = RGB * Alpha + Background * (1 - Alpha)
        image_np = image_np[:, :, :3] * image_np[:, :, 3:4] + (1 - image_np[:, :, 3:4]) * 0.5
        
        final_image = Image.fromarray((image_np * 255.0).astype(np.uint8))
        
        return final_image, output_image
    except Exception as e:
        logging.error(f"Error processing image: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def generate_3d_model(image, output_path, device=None):
    """
    Generates a 3D model from an image using TripoSR.
    """
    logging.info("Loading TripoSR model...")
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logging.info(f"Using device: {device}")

    try:
        model = TSR.from_pretrained(
            "stabilityai/TripoSR",
            config_name="config.yaml",
            weight_name="model.ckpt",
        )
        model.renderer.set_chunk_size(1024)
        model.to(device)

        logging.info("Running inference...")
        with torch.no_grad():
            scene_codes = model(image, device=device)

        logging.info("Exporting mesh...")
        # extract_mesh(scene_codes, has_vertex_color=True, resolution=256)
        meshes = model.extract_mesh(scene_codes, True, resolution=256)
        
        # Check if output path has a directory
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        meshes[0].export(output_path)
        logging.info(f"Saved mesh to {output_path}")
            
    except Exception as e:
        logging.error(f"Error generating 3D model: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description="Convert 2D images to 3D models using TripoSR")
    parser.add_argument("--input_dir", default="input", help="Directory containing input 2D images")
    parser.add_argument("--output_dir", default="output", help="Directory to save output 3D models")
    parser.add_argument("--processed_dir", default="processed", help="Directory to save background-removed images")
    parser.add_argument("--device", default=None, help="Device to use (e.g., 'cpu', 'cuda:0'). If not specified, auto-detects.")
    
    args = parser.parse_args()
    
    # Create directories if they don't exist
    for d in [args.input_dir, args.output_dir, args.processed_dir]:
        if not os.path.exists(d):
            os.makedirs(d)
    
    if os.path.isdir(args.input_dir) and not os.listdir(args.input_dir):
        logging.info(f"Created input directory: {args.input_dir}. Please put images here.")

    # Supported extensions
    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    
    # Process all files in input directory
    files = [f for f in os.listdir(args.input_dir) if os.path.splitext(f)[1].lower() in valid_extensions]
    
    if not files:
        logging.warning(f"No images found in {args.input_dir}")
        return

    logging.info(f"Found {len(files)} images to process.")

    for filename in files:
        input_path = os.path.join(args.input_dir, filename)
        name_without_ext = os.path.splitext(filename)[0]
        output_filename = f"{name_without_ext}.obj"
        output_path = os.path.join(args.output_dir, output_filename)
        processed_path = os.path.join(args.processed_dir, f"{name_without_ext}.png")
        
        logging.info(f"Starting conversion: {filename} -> {output_filename}")
        
        try:
            # Step 1: Process Image (Remove BG + Center)
            processed_image, rgba_image = process_image(input_path)
            if processed_image is None:
                continue
                
            # Save background-removed image
            rgba_image.save(processed_path)
            logging.info(f"Saved background-removed image to {processed_path}")

            # Step 2: Generate 3D
            generate_3d_model(processed_image, output_path, device=args.device)
        except Exception as e:
            logging.error(f"Failed to convert {filename}: {e}")

    logging.info("Batch processing complete.")

if __name__ == "__main__":
    main()
