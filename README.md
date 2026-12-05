# gsplat wheels

Prebuilt [gsplat](https://github.com/nerfstudio-project/gsplat) wheels for Windows, with the CUDA kernels compiled in.

Each release has one wheel for one set of pins: gsplat commit, Python, torch, CUDA and GPU architecture. The release name gives the pins. To build a new wheel, edit `env` in `.github/workflows/build.yml` and push. `patch_msvc.py` changes the gsplat sources so that MSVC compiles them.
