# Vecna 3D

> Transform single 2D images into 3D models rapidly using state-of-the-art AI.

Vecna 3D is a Python-based pipeline that automatically converts standard 2D images into rich 3D `.obj` meshes. Under the hood, it combines high-quality background removal using `rembg` with the powerful [TripoSR](https://github.com/VAST-AI-Research/TripoSR) single-image 3D reconstruction model by Stability AI.

## ✨ Features

- **Automated Background Removal:** Perfectly isolates the subject from any image background using `rembg`.
- **Fast 3D Reconstruction:** Powered by TripoSR, resulting in high-quality `.obj` 3D meshes ready for use in Blender, Unity, or Godot.
- **Batch Processing:** Seamlessly converts entire directories of images without manual intervention.
- **Optimized Pre-processing:** Automatically handles alpha-channel blending and foreground centering to ensure the best possible 3D output.
- **GPU Acceleration:** Fully utilizes CUDA hardware automatically, providing rapid inference speeds.

## 🚀 Quick Start

1. **Environment Setup:** Make sure you have the required dependencies or use the pre-configured `venca_3d` Conda environment.
2. **Add Images:** Place your `.png`, `.jpg`, `.jpeg`, or `.webp` files into the `input/` folder.
3. **Run Process:**
   Simply execute the startup script on Windows:
   ```cmd
   run.bat
   ```

## 📁 Directory Structure

- `input/`: Drop your raw 2D images here.
- `processed/`: The tool stores intermediate images here (background cleaned and centered).
- `output/`: Your final 3D `.obj` models will be saved here.
- `main.py`: The core script handling the AI pipeline.

## 💻 Manual Usage

You can override the default directories or specify a computing device (e.g., `cpu` or `cuda:0`):

```bash
python main.py --input_dir input --output_dir output --processed_dir processed --device cuda:0
```
