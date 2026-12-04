# Dependencies

## Choosing what to install

The code is modular: install only what you need. `fast_tissue_rec` has a small CPU-only core plus optional extras, and the CUDA kernel is only compiled when a CUDA compiler is available.

| You want to run                                 | Install                                 | Needs                                        |
| ----------------------------------              | ----------------------                  | ---------------                              |
| Rectification, feature tracking                 | `fast_tissue_rec`                       | nothing beyond Python                        |
| + bundle adjustment (`run_slam`)                | `kinematic_ba` + `fast_tissue_rec[ba]`  | vcpkg (C++ build)                            |
| + stereo depth estimation                       | `fast_tissue_rec[depth]`                | CUDA 13.2, TensorRT engine                   |
| + volumetric fusion                             | `fast_tissue_rec[fusion]`               | CUDA 13.2 (`nvcc`, compiles the TSDF kernel) |
| + visualization scripts                         | `fast_tissue_rec[viz]`                  | —                                            |
| Reconstruction evaluation (registration + RMSE) | `fast_tissue_rec[eval]`                 | nothing beyond Python (no CUDA)              |
| Full pipeline (`python -m fast_tissue_rec`)     | `kinematic_ba` + `fast_tissue_rec[all]` | all of the above                             |

Extras can be combined, e.g. `fast_tissue_rec[depth,viz]`.

Exact tested versions are kept per package in `src/kinematic_ba/requirements.txt` and `src/fast_tissue_rec/requirements.txt` (the top-level `requirements.txt` includes both). Pass them with `-c` (constraints): pip then pins only the packages your chosen extras actually pull in.

## Dependencies

This code is built and tested on Ubuntu 24.04, with the system version of Python (3.12) and CUDA v13.2. Newer releases may work.

> **TL;DR:** once CUDA and vcpkg are installed, set these environment variables before running `pip install` (e.g. in your `~/.bashrc`):
>
> ```sh
> # for pycuda, fusion and depth
> export PATH=/usr/local/cuda-13.2/bin:$PATH
> # for bundle adjustment
> export VCPKG_ROOT=/home/user/vcpkg/
> export PATH=$PATH:$VCPKG_ROOT
> ```

- **kinematic_ba** needs [vcpkg](https://vcpkg.io) with `VCPKG_ROOT` defined, plus a few system build tools. See [src/kinematic_ba/README.md](../src/kinematic_ba/README.md) for the full build instructions.
- **fast_tissue_rec[depth]** and **[fusion]** need the CUDA Toolkit v13.2 (for `nvcc` and the CUDA runtime used by cupy/pycuda). They are independent: `[fusion]` works on precomputed depth maps and needs neither TensorRT nor the engine. TensorRT 11.1 is installed from pip; its version must match the one used to build the FoundationStereo engine (`trtexec` comes with a full TensorRT install, see below).
  - [CUDA Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html). Make sure you follow the "Post-installation actions" to update your environment variables.
  - [Installing TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/installing.html). Note that downloading TensorRT unfortunately requires signing up for an NVidia developer account. For TensorRT, only the Debian or Tar installation methods will work easily - the Debian package route is the easiest, but only allows one version of CUDA/TensorRT to be installed. If you already have a conflicting version installed, use the Tar File method to install a different local version. For the Debian package method, on Step 5 make sure you choose the "Full C++ and Python Runtime" option.

### (Fast) FoundationStereo

Only needed for `fast_tissue_rec[depth]`. We run FoundationStereo via TensorRT. For best performance, the TensorRT engine needs to be optimized for the specific GPU that inference will be run on. You will need to download `fast_foundationstereo.onnx` and `fast_foundationstereo.yaml` from the [PSI OneDrive](https://livejohnshopkins.sharepoint.com/:f:/s/ARPA-HPSI2/IgBLpH8TGMQVRrW2QIjId3vXAeG2d2X0vrdV76U3EqjziJQ?e=wAGVui), and place them in a models directory of your choice.

Run
```sh
trtexec --memPoolSize=workspace:24G --onnx=<models_dir>/fast_foundationstereo.onnx --saveEngine=<models_dir>/finetuned_foundation_stereo_32_iters.engine
```
in order to produce the optimized engine. This may take several minutes to run depending on your GPU.

The engine and YAML config are copied into the `fast_tissue_rec` package at build time, so `<models_dir>` must contain `finetuned_foundation_stereo_32_iters.engine` and `fast_foundationstereo.yaml` (these names are loaded by `fusion/depth_estimation.py`). Point the build at the folder with the CMake cache variable `MODELS_DIR`. If the files are not found, the package still installs, with a warning, and depth estimation is unavailable.

Once the dependencies are in place, return to [Installing the packages](../README.md#installing-the-packages) in the main README.
