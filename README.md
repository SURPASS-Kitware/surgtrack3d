# A Fast Framework for Metric 3D Reconstructions and Vision-Based Tracking for Surgical Robotic Platforms

<p align="center">
  <img src="gif/main_animation.gif" alt="RGB, depth, reconstructed mesh, and AR overlay" width="60%">
</p>

<h3 align="center">
  <a href="https://www.authorea.com/doi/full/10.22541/authorea.15012859/v1">paper (preprint)</a> | <a href="https://doi.org/10.5281/zenodo.24322549">dataset</a> | <a href="https://youtu.be/au0IyaZDCOo">video presentation</a>
</h3>

Juan Antonio Barragan, Brendan Burkhart, Balazs Vagvolgyi, Roger D. Soberanis-Mukul, Mathias Unberath, Peter Kazanzides, and Emad Boctor

*Submitted to Healthcare Technology Letters*

This repository hosts the code for a fast Structure-from-Motion pipeline for surgical robotic platforms with the following features:
- **Metric sparse 3D reconstructions** and camera pose optimization by using robot kinematics during bundle adjustment.
- **Mesh generation** with a volumetric fusion approach.

## Table of contents

<!--toc:start-->
- [A Fast Framework for Metric 3D Reconstructions and Vision-Based Tracking for Surgical Robotic Platforms](#a-fast-framework-for-metric-3d-reconstructions-and-vision-based-tracking-for-surgical-robotic-platforms)
  - [Table of contents](#table-of-contents)
  - [Pipeline Overview](#pipeline-overview)
  - [Installation](#installation)
  - [Usage](#usage)
  - [Datasets](#datasets)
  - [Citation](#citation)
  - [License](#license)
<!--toc:end-->



## Pipeline Overview

[↑ Back to table of contents](#table-of-contents)

<p align="center">
  <img src="docs/pipeline.svg" alt="Pipeline: rectified stereo video goes to a feature tracker and a stereo depth estimator; 2D tracks plus robot kinematic camera poses go to bundle adjustment; refined poses, sparse point cloud and dense depth maps are fused volumetrically into a registered mesh" width="100%">
</p>

The pipeline receives recorded stereo video of the robot scanning a region of tissue, and produces a metric, registered PLY mesh of the scanned tissue. It consists of
 - a 2D feature tracking module based on the AKAZE feature detector and the Kanade-Lucas-Tomasi tracker,
 - a bundle adjustment module built on the Ceres optimizer, using the robot's kinematic camera poses as priors,
 - a stereo depth estimation module built on (Fast)FoundationStereo,
 - and a GPU-accelerated volumetric fusion module.


### Repository layout

The code is split into two pip-installable packages:

```
surgtrack3d/
├── src/
│   ├── kinematic_ba/      C++ bundle adjustment (Ceres) + pybind11 bindings  → see src/kinematic_ba/README.md
│   └── fast_tissue_rec/   Python pipeline: tracker, depth estimator, volumetric fusion, run_* scripts, visualization
├── scripts/               batch scripts for rectification and reconstruction
└── docs/                  pipeline diagram and Sphinx API docs (docs/api)
```

| Package | Language | Build requirements | Provides |
|---|---|---|---|
| [`kinematic_ba`](src/kinematic_ba) | C++20 + Python bindings | vcpkg (Ceres, Eigen, pybind11) | `kinematic_ba.slam` |
| [`fast_tissue_rec`](src/fast_tissue_rec) | Python + CUDA kernel | CUDA Toolkit, TensorRT | tracking, depth, fusion, `python -m fast_tissue_rec` |

`fast_tissue_rec` depends on `kinematic_ba`, so install `kinematic_ba` first.

## Installation

[↑ Back to table of contents](#table-of-contents)

**Before installing, please read [dependencies.md](docs/dependencies.md) to choose what to install and set up the required dependencies (CUDA, TensorRT, vcpkg, FoundationStereo engine).**

### Installing the packages

Create a virtual environment:
```sh
python3 -m venv .venv
source .venv/bin/activate
```

**Lightweight (CPU only, e.g. rectification and tracking):**
```sh
pip install ./src/fast_tissue_rec -c src/fast_tissue_rec/requirements.txt
```

**Evaluation only (no CUDA, works on macOS/Linux):**
```sh
pip install "./src/fast_tissue_rec[eval]" -c src/fast_tissue_rec/requirements.txt \
    -C cmake.define.FTR_BUILD_CUDA=OFF
```

**Full pipeline**, from the repository root:
```sh
pip install ./src/kinematic_ba -c src/kinematic_ba/requirements.txt
pip install "./src/fast_tissue_rec[all]" -c src/fast_tissue_rec/requirements.txt \
    -C cmake.define.MODELS_DIR=<models_dir>
```

Build options for `fast_tissue_rec` (pass with `-C cmake.define.<NAME>=<value>`):

| Option | Default | Meaning |
|---|---|---|
| `FTR_BUILD_CUDA` | `AUTO` | Build the TSDF CUDA kernel: `AUTO` (if `nvcc` is found), `ON` (required), `OFF` (skip) |
| `MODELS_DIR` | see `CMakeLists.txt` | Folder with the FoundationStereo engine and YAML config |
| `TSDF_CUDA_ARCHITECTURES` | `native` | GPU architecture for the TSDF kernel |

The TSDF CUDA kernel is compiled for the GPU in the machine (`native`). On a machine with **different GPU models**, this fails (`Option '--cubin' is not allowed when compiling for multiple GPU code instances`); pass the compute capability (with `-real`) of the GPU used at runtime (CUDA device 0) instead, e.g. `-C cmake.define.TSDF_CUDA_ARCHITECTURES=120-real` for an RTX 5090.

Both packages also support editable installs (`pip install -e <path> --no-build-isolation`); see [src/kinematic_ba/README.md](src/kinematic_ba/README.md#editable-install).

### Building documentation

You can also build Sphinx documentation for the Python modules. With both packages installed in your venv (plus the `[docs]` extra), run `make html` from `docs/api/`. This will generate the documentation at `docs/api/_build/html/index.html`, which can be opened in a browser.

## Usage

[↑ Back to table of contents](#table-of-contents)

The following instructions are written assuming that you are inside a folder with a subfolder `./input_data` containing your camera calibration `calibration.json`, raw kinematic camera poses `ecm_poses.json`, and rectified stereo videos `left_rect.avi`, `right_rect.avi`. Adjust input/output arguments as necessary.

Also, for the individual steps/visualization, please run `export SCRIPTS=<absolute path to repository root>/src/fast_tissue_rec/fast_tissue_rec`. This just makes the following commands less verbose, but is not otherwise necessary.

### Running full reconstruction

To run the entire pipeline, use
```sh
python -m fast_tissue_rec -c ./input_data/calibration.json -l ./input_data/left_rect.avi -r ./input_data/right_rect.avi -p ./input_data/ecm_poses.json -o ./result/output_mesh.ply
```

### Batch processing the released datasets

`scripts/` processes the datasets in the layout released on Zenodo (`dataset/raw_data/<dataset>/` and `data_intermediate_outputs/rectified_videos/<dataset>/`). By default both scripts look for these folders in the parent folder of this repository; set `DATA_ROOT` (or `RAW_DIR`, `RECT_DIR`, `OUT_DIR`) to point elsewhere.
```sh
./scripts/run_rectification.sh                # raw_data -> rectified_videos (lightweight install is enough)
./scripts/run_reconstructions.sh              # all datasets: tracking -> BA -> depth -> fusion
./scripts/run_reconstructions.sh intestines   # a single dataset
```
Reconstructions are written to `data_intermediate_outputs/reconstruction/<dataset>/` with one log per step in `logs/`.

### Running individual steps

Individual steps of the pipeline can be run one at a time for easier analysis and debugging.

0. Rectifying raw stereo video (only needs the lightweight install):
   ```sh
   python -m fast_tissue_rec.preprocessing.rectify_stereo_video --calibration input_data/calibration.json --left-video raw/left.mkv --right-video raw/right.mkv --output-dir input_data
   ```
   This writes `left_rect.mkv` and `right_rect.mkv` to `--output-dir` (or next to the inputs if omitted). The calibration must contain `rect_image_width`/`rect_image_height`. To rectify all released datasets, see `scripts/run_rectification.sh`.

1. Running feature tracking:
   ```sh
   python $SCRIPTS/run_tracking.py -l input_data/left_rect.mkv -r input_data/right_rect.mkv -p input_data/ecm_poses.json -o tracking_output
   ```
   This will produce a folder `tracking_output` containing 2D feature tracks in a sub-folder named `tracks`, subsampled stereo frames in `images/` indexed by `images/stereo_index.json`, and subsampled camera poses in `ecm_poses.json`.

2. Running SLAM
    ```sh
    python $SCRIPTS/run_slam.py -c ./input_data/calibration.json -p ./tracking_output/ecm_poses.json -f ./tracking_output/tracks/ --poses-output ./tracking_output/slam_poses.json --features-output ./tracking_output/features.csv
    ```
    This will produce a CSV file containing 3D feature positions, and a JSON file containing refined camera poses.

3. Running depth estimation
    ```sh
    python $SCRIPTS/run_depth_estimation.py -c ./input_data/calibration.json -s ./tracking_output/images/stereo_index.json --output-dir ./depth_maps/
    ```
    This will produce the depth maps saved in float32 TIFF format, as well as a JSON "index file" named "depth_map_index.json" in the output directory containing a list of paths to the depth maps. Note: most image viewers can't display 32-bit formats, see depth map visualization below instead.

4. Running volumetric fusion
    ```sh
    python $SCRIPTS/run_fusion.py -c ./input_data/calibration.json -s ./tracking_output/images/stereo_index.json -d ./depth_maps/depth_map_index.json -p ./tracking_output/slam_poses.json -f ./tracking_output/features.csv -o ./result/output_mesh.ply
    ```
    This will produce the final 3D reconstruction as a PLY mesh file.

### Visualization tools

- Visualizing 2D feature tracks compared to projections of 3D features (you must run the individual steps for both feature tracking and SLAM):
  ```sh
  python $SCRIPTS/visualization/visualize_features_2d.py -c ./input_data/calibration.json -f ./tracking_output/features.csv -p ./tracking_output/slam_poses.json -s ./tracking_output/images/stereo_index.json -t ./tracking_output/tracks -o ./features_visualization
  ```
- Visualizing 3D features (you must run the individual steps for both feature tracking and SLAM):
  ```sh
  python $SCRIPTS/visualization/visualize_features_3d.py -f ./tracking_output/features.csv -o features3d.ply
  ```
  The mesh file output `features3d.ply` can be opened in e.g. Meshlab (you may need to increase the point size to see the feature points), or another 3D viewer.
- Visualizing raw or SLAM camera trajectories:
  ```sh
  python $SCRIPTS/visualization/visualize_camera_trajectory.py -p ./tracking_output/<ecm_poses.json or slam_poses.json> -o camera_trajectory.ply 
  ```
  Again, mesh output can be viewed in Meshlab or other PLY viewer.
- Visualizing depth maps as 2D images:
  ```sh
  python $SCRIPTS/visualization/visualize_depth_maps.py -d ./depth_maps/depth_map_index.json -o ./depth_maps
  ```
- Visualizing depth maps as 3D point clouds:
  ```sh
  python $SCRIPTS/visualization/visualize_depth_clouds.py -d ./depth_maps/depth_map_index.json -s ./tracking_output/images/stereo_index.json -c ./input_data/calibration.json -p ./tracking_output/slam_poses.json -o ./depth_maps
  ```
  This will produce a separate PLY file for each frame, which can be viewed in Meshlab. Make sure to set the point shading to "None" to properly view the colors. The point clouds are registered in the world/robot frame, so you can easily view multiple of them simultaneously.

### Evaluation

Register each reconstruction to its ground-truth mesh (similarity transform, ground truth = target) and compute the source→target surface RMSE ± STD in mm, as reported in the paper:

```sh
python -m fast_tissue_rec.evaluation.run_evaluation \
    --recon_dir data_intermediate_outputs/reconstruction \
    --gt_dir dataset/ground_truth_meshes \
    --output_dir data_intermediate_outputs/results
```

This writes, per reconstruction, `<output_dir>/<name>/` (transform, aligned mesh, report, overlay/heatmap) and a summary `<output_dir>/reconstruction_metrics.csv`. The two steps can also be run on a single pair:

```sh
python -m fast_tissue_rec.evaluation.register_meshes --source rec.ply --target gt.obj --out_dir out --seed 47
python -m fast_tissue_rec.evaluation.reconstruction_metrics out/aligned_source.ply gt.obj
```

## Datasets

[↑ Back to table of contents](#table-of-contents)

TBD

## Citation

[↑ Back to table of contents](#table-of-contents)

TBD

## License

[↑ Back to table of contents](#table-of-contents)

TBD
