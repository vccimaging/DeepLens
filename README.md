<div align="center">
    <img src="assets/logo.png" alt="DeepLens logo" width="400px" >
</div>

# DeepLens

DeepLens is a differentiable optical lens simulator for computational imaging and optical design. It supports multiple optical models (e.g., ray tracing, wave propagation, ray-wave model, surrogate PSF network). DeepLens can be used for (1) end-to-end optics-algorithm co-design, (2) automated optical design, and (3) image simulation for synthetic datasets.

DeepLens helps researchers and engineers rapidly prototype and design custom optical systems. DeepLens is also **AI-native**: ask your agent to call DeepLens directly, so that its optical reasoning is grounded in real simulation, for example, `Use DeepLens as optical simulator, compute the MTF of this lens`.

<p align="center">
    <a href="https://ai4optics.com/deeplens/"><img src="https://img.shields.io/badge/Docs-blue?style=flat&logo=readthedocs&logoColor=white" alt="Docs"/></a>
    <a href="https://github.com/singer-yang/DeepLens-tutorials"><img src="https://img.shields.io/badge/Tutorials-black?style=flat&logo=github&logoColor=white" alt="Tutorials"/></a>
    <a href="https://pypi.org/project/deeplens-core/"><img src="https://img.shields.io/pypi/v/deeplens-core?label=PyPI&color=orange&logo=pypi&logoColor=white" alt="PyPI"/></a>
    <a href="https://deepwiki.com/vccimaging/DeepLens"><img src="https://deepwiki.com/badge.svg" alt="Ask DeepWiki"/></a>
</p>

## News

- **08/14/2025**: DeepLens joins OpenAI's "Codex for Open Source". We will build AI-native optical simulation and design tools.
- **08/09/2025**: We released [DeepO](https://ai4optics.com/deepo/), an AI optical design platform.

## Why DeepLens

Commercial optical design software (Zemax, Code V, etc.) is built for a human designer clicking through a GUI. DeepLens is built for optics that lives inside a PyTorch training loop, where the lens is a set of learnable parameters optimized jointly with a neural network, and gradients flow through the optics.

|                        | DeepLens                                    | Zemax / Code V             |
| ---------------------- | ------------------------------------------- | -------------------------- |
| **Gradients**          | Analytic, via autograd                      | Finite differences         |
| **Python**             | Native (tensors in, tensors out)            | External API bridge        |
| **Hardware**           | GPU (CUDA / ROCm), batched                  | Mostly CPU-bound           |
| **End-to-end co-design** | Optics + ISP + network in one graph        | Not supported              |
| **Agent-scriptable**   | Plain Python, no GUI in the loop            | GUI-centric                |
| **License**            | Free, Apache-2.0                            | Commercial                 |

See the [GeoLens design guide](deeplens/geolens_pkg/README.md) for spectral designs, pupil sampling, off-axis diffraction, MTF and expanded Levenberg-Marquardt optimization.

The [Monte Carlo tolerance add-on](addons/README.md) evaluates manufacturing errors against optical measurements or custom acceptance limits.
The [thermal add-on](addons/deeplens_thermal/README.md) models changes in glass index, lens geometry and focus with temperature and air pressure.
The [stray-light add-on](addons/deeplens_flare/README.md) traces lens ghosts and sensor reflections by deterministic ray splitting or Monte Carlo sampling.

## Applications

#### 1. Lens Analysis and Image Simulation

DeepLens supports comprehensive lens analysis (spot diagram, PSF, MTF, distortion, etc.) and photorealistic image simulation with spatially varying, depth-dependent aberrations.

<div align="center">
    <img src="assets/feature.png" alt="Lens Analysis and Image Simulation"/>
</div>

#### 2. Automated Geometric Lens Design

Fully automated lens design from scratch with gradient-based optimization and advanced optimization algorithms.

> **Note:** Automated lens design is now actively maintained in the [**AutoLens**](https://github.com/AI4Optics/AutoLens) project. If your focus is automated lens design, we recommend using the AutoLens repo instead, as it receives dedicated updates and improvements for this use case.

[![paper](https://img.shields.io/badge/NatComm-2024-orange)](https://www.nature.com/articles/s41467-024-50835-7) [![quickstart](https://img.shields.io/badge/AutoLens-green)](https://github.com/AI4Optics/AutoLens)

<div align="center">
    <img src="assets/autolens1.gif" alt="AutoLens" height="270px"/>
    <img src="assets/autolens2.gif" alt="AutoLens" height="270px"/>
</div>

#### 3. Neural Lens PSF Representation

A surrogate network for efficient lens PSF representation, supporting fast and accurate image simulation with spatially varying aberrations and defocus.

[![paper](https://img.shields.io/badge/TPAMI-2023-orange)](https://ieeexplore.ieee.org/document/10209238) [![link](https://img.shields.io/badge/Project-green)](https://github.com/vccimaging/Aberration-Aware-Depth-from-Focus)

<div align="center">
    <img src="assets/implicit_net.png" alt="Neural lens PSF representation" height="150px"/>
</div>

#### 4. Hybrid Ray-Wave Optical Model

Differentiable ray-wave optical model for accurate lens aberration and diffraction element simulation, supporting end-to-end refractive-diffractive lens design.

[![paper](https://img.shields.io/badge/SiggraphAsia-2024-orange)](https://dl.acm.org/doi/10.1145/3680528.3687640)

<div align="center">
    <img src="assets/hybridlens.png" alt="Hybrid ray-wave optical model" height="200px"/>
</div>

#### 5. Non-Sequential Model and Polarization Tracing

Non-sequential polarization tracing to accurately simulate the polarization state of light passing through a geometric waveguide AR display. End-to-end optimization for coating film inverse design targeting the out-coupling eyebox response.

<div align="center">
    <img src="assets/diffgwg.jpg" alt="Non-sequential polarization ray tracing for AR waveguide display" height="200px"/>
</div>

#### 6. End-to-End Computational Imaging

DeepLens serves as the differentiable optics engine in [**End2endImaging**](https://github.com/vccimaging/End2endImaging), an end-to-end differentiable computational imaging framework. End2endImaging integrates optics, sensor/ISP simulation, and neural reconstruction networks into a single PyTorch computation graph, enabling joint optimization of the entire camera pipeline.

<div align="center">
    <img src="assets/end2end.png" alt="End2endImaging" height="200px"/>
</div>

## Installation

Clone this repo:

```
git clone https://github.com/vccimaging/DeepLens
cd DeepLens
```

Use Python 3.12. On Linux and Windows with NVIDIA GPUs, the requirements install
PyTorch 2.10.0+cu128 and torchvision 0.25.0+cu128. On Apple-silicon macOS, they
install the native PyTorch 2.10.0 and torchvision 0.25.0 wheels.

Create a conda environment:

```
conda create -n deeplens_env python=3.12
conda activate deeplens_env

python -m pip install -r requirements.txt
```

Or create the same environment directly from the repository root:

```
conda env create -f environment.yml -n deeplens_env
conda activate deeplens_env
```

Run the demo code:

```
python 0_hello_geolens.py
```

Additional examples are in [`examples/`](examples/). Run them as modules from the repository root.

```bash
python -m examples.1_design_geolens
```

## Use DeepLens with an Agent through MCP

The optional [Model Context Protocol](https://modelcontextprotocol.io/) server lets an agent discover and call local DeepLens analysis tools. The agent starts a Python process over stdio; no hosted endpoint or LLM API key is required by the server.

### One-command installation and registration

Distribute the server through the `deeplens-core` Python package; a hosted DeepLens service is not needed. The commands below require [uv](https://docs.astral.sh/uv/getting-started/installation/) and the corresponding client CLI on `PATH`. They use macOS/Linux shell syntax. Without `--workspace`, the server uses the directory the client starts it in: Claude Code starts it in your current project, so one user-scope registration works in every project. The Codex commands pin the workspace to the directory you run them from.

**Release status:** The MCP interface in this checkout is not yet available in the published PyPI package. These PyPI commands require a new release containing the `mcp` extra and `deeplens-mcp` entry point. Until then, use the source-checkout instructions below.

For Codex desktop, CLI, or IDE on the same host:

```bash
uv tool install --python 3.12 'deeplens-core[mcp]' && codex mcp add deeplens -- "$(uv tool dir --bin)/deeplens-mcp" --workspace "$PWD"
```

For Claude Code, registered for your user account:

```bash
uv tool install --python 3.12 'deeplens-core[mcp]' && claude mcp add --scope user deeplens -- "$(uv tool dir --bin)/deeplens-mcp"
```

`uv tool install` prepares an isolated Python environment and installs the dependencies before the agent connects. Registration saves an absolute executable path, so desktop apps do not depend on your activated shell environment. CPU and float64 are the server defaults; Claude Code defaults to stdio. For release-specific instructions, pin the tested package version in the installation command.

If DeepLens is already installed, only registration is needed:

```bash
codex mcp add deeplens -- "$(uv tool dir --bin)/deeplens-mcp" --workspace "$PWD"
claude mcp add --scope user deeplens -- "$(uv tool dir --bin)/deeplens-mcp"
```

In Codex desktop, open **Settings → MCP servers**, then restart the connection after registration. Codex clients on the same host share their MCP configuration. In Claude Code, restart the session or reconnect through `/mcp`. Check that `deeplens` connects and exposes the ten tools below. Installation and registration are handled by the shell command; reconnection is an action in the running client. See the [Codex MCP documentation](https://learn.chatgpt.com/docs/extend/mcp?surface=cli) and [Claude Code MCP documentation](https://code.claude.com/docs/en/mcp).

### Install from a source checkout

From this checkout, activate your Python 3.12+ environment and install:

```bash
python -m pip install -e ".[mcp]"
```

Use an existing workspace directory for lens files and generated results. Launch manually with either command, or let your agent launch it using the registration commands below:

```bash
deeplens-mcp --workspace /absolute/path/to/optics-work --device cpu --precision float64
python -m deeplens_mcp --workspace /absolute/path/to/optics-work --device cpu
```

The default precision is `float64`. A manual launch waits for MCP messages on stdin. Agent applications should use the environment's **absolute Python path**, because desktop apps may not inherit an activated conda environment.

For Codex:

```bash
codex mcp add deeplens -- /absolute/path/to/env/bin/python \
  -m deeplens_mcp --workspace /absolute/path/to/optics-work --device cpu
codex mcp list
```

For Claude Code:

```bash
claude mcp add --transport stdio deeplens -- /absolute/path/to/env/bin/python \
  -m deeplens_mcp --workspace /absolute/path/to/optics-work --device cpu
claude mcp list
```

Restart or reconnect your agent after registration, and check `/mcp` in Codex CLI or Claude Code. Put a lens file such as `lens.json` (DeepLens JSON, Zemax `.zmx`, or Code V `.seq`) in the workspace, then ask:

> Use DeepLens to inspect `lens.json` and show its layout. Compute its geometric PSF on axis and meridional MTF at relative field 0.7, at 550 nm. Explain the sampling settings and any warnings.

| Tool | Result |
| --- | --- |
| `inspect_lens` | Prescription and derived properties with units: focal length, F-number, FoV, total track, back focal length, sensor Nyquist, diffraction cutoff and Airy radius, and the sensor's offset from best focus at the object distance |
| `plot_layout` | Lens layout and traced rays, with element, group and surface counts |
| `analyze_spots` | Polychromatic spot radii and ray throughput per field, with their minimum and maximum over fields; `spot_diagram=true` adds the spot diagram |
| `compute_psf` | Geometric PSF at a normalized `field_xy` position, with the Airy radius |
| `plot_psf_map` | RGB geometric PSFs on a grid across the sensor, in one image |
| `compute_mtf_fields` | MTF at several relative fields and every RGB wavelength in one call, with the minimum and maximum over fields, wavelengths and orientations at each frequency (geometric and with diffraction) and where each occurs |
| `compute_distortion` | Chief-ray distortion and lateral colour (each RGB wavelength's image height minus the primary's) per field, axis to corner, for an object at infinity, for the file as saved and refocused for infinity, with their ranges over fields and the worst values in µm, pixels and against the Airy radius |
| `compare_refocus` | The file as saved and a copy refocused for the object distance, measured at the same fields: spot RMS and MTF with diffraction per field, wavelength and orientation, every value that gets worse, and the refocused copy saved for the other tools |
| `compute_mtf` | Tangential and sagittal MTF curves at a relative field (fraction of the half-diagonal FoV, 1 = corner) or a field angle, their values at chosen frequencies (default sensor Nyquist/4, /2, /1), the diffraction-limited MTF there and its product with the geometric MTF (the estimate to check specs against), and the field's angle |
| `generate_camera_rays` | Camera-local rays, validity, pixel mapping, and geometric weights for an external renderer |

The server accepts any lens file that `GeoLens` loads (`.json`, `.zmx`, or `.seq`, at most 1 MiB) inside the workspace, or inside the system temporary directories where agents keep scratch copies; start it with `--workspace-only` to read the workspace alone. `lens_path` is relative to the workspace or absolute; omitted, it is the workspace's only top-level lens file (or `lens.json`). `inspect_lens` also saves the lens as native DeepLens JSON, which converts Zemax and Code V files. Use `wavelength_nm` for monochromatic calculations and positive `object_distance_mm` for object distance; omitting the distance uses the prescription. `field_xy` gives normalized sensor x/y coordinates for PSF. MTF's `relative_field` in [0, 1] is the object angle over the half-diagonal FoV, so 1 means the full field at the sensor corner, as in spot analysis; `field_angle_deg` sets the angle instead, and results report each field's angle. `ray_aiming=true` aims collimated bundles at the stop for wide-angle lenses with a small stop. Spot analysis uses the same relative fields, up to the real half-diagonal FoV, and reports each angle in degrees. A `seed` controls repeatable sampling.

For finite object distances, the MTF tools and `compute_psf` use the working F-number for each field and wavelength when supported. The on-axis prescription values from `inspect_lens` use the nominal F-number. At infinity and for unsupported aperture models the nominal approximation applies.

Use `object_distance_mm=1e9` for infinity. At infinity, spot analysis, geometric PSFs and MTF use collimated rays and respect `ray_aiming`. Finite object points use point-source rays. `compare_refocus` keeps the saved lens's object angles fixed and flags angles outside the refocused sensor field. Check `metadata.assumed_sensor_fields` and the warnings before using pixel-based results.

Analysis calculations are bounded: at most 16,384 PSF rays per field and wavelength, a 128 × 128 PSF kernel, nine spot fields, six fields by four wavelengths per multi-field MTF call, nine fields by four wavelengths per refocus comparison, a 9 × 9 PSF map, and 41 distortion fields. Results include numerical summaries that name the lens file measured and its sensor offset from best focus (`lens_state`) and PNG previews where applicable; full artifacts are saved under `<workspace>/.deeplens-mcp`. Zero surviving rays are reported as unavailable measurements. Lens files are read only. Optimization, coherent PSF, arbitrary code execution, and hosted access are outside the MCP interface's scope. The examples above use CPU; they make no CUDA performance claim. Tool results passed to an agent's hosted model may leave your machine.

### Use a real lens in Blender or another renderer

`generate_camera_rays` accepts the renderer's **active sensor width/height in mm**, **full output resolution**, **focus distance**, **wavelength**, and a **pixel tile/sample budget**. DeepLens refocuses a temporary lens and traces backward from its sensor into the scene. The tool returns a non-pickled NPZ bundle of outgoing origins/directions, validity, geometric weights, and pixel/sample indices, capped at 65,536 rays per call. Splitting an image into tiles with the same seed and samples per pixel preserves the samples.

Example MCP arguments:

```json
{
  "lens_path": "lens.json",
  "sensor_size_mm": [6.0, 4.5],
  "resolution_px": [640, 480],
  "focus_distance_mm": 1000.0,
  "wavelength_nm": 550.0,
  "tile_px": [304, 224, 32, 32],
  "samples_per_pixel": 16
}
```

Rays use camera-local **+X right, +Y up, −Z toward the scene**, with the first lens vertex as origin; positions are in **mm**. The renderer applies camera extrinsics and world-unit conversion, then continues scene shading/light transport. Positive focus distance is axial from this origin; `null` requests infinity. Lens aperture comes from the prescription. Invalid rays retain zero weight and must remain in the attempted-sample denominator.

The [renderer contract](deeplens_mcp/RENDERER_CONTRACT.md) defines every parameter, array, coordinate and weight. The [Blender example](examples/blender_camera_rays.py) extracts camera inputs and continues exported rays through `scene.ray_cast`, producing a linear world-normal diagnostic EXR. It does not replace the stock Cycles camera or evaluate Cycles materials; a production renderer integrates the ray bundle at its own camera interface. The geometric weights omit coating/Fresnel losses and use an approximate exit-pupil sampling domain.

To run the focused checks after installing the MCP extra and pytest:

```bash
python -m pip install pytest
python -m pytest test/test_mcp*.py test/test_design_constraints.py test/test_sensor_ray_sampling.py
```

## In-House Extensions

The modules below are implemented and working in house, but are not part of the public release yet. If your project needs one, get in touch and we are happy to grant access or collaborate.

1. **GPU Kernel Acceleration.** Custom kernels for NVIDIA and AMD GPUs: >10x speedup and >90% less GPU memory, enough to run full designs on a laptop.
2. **Polarization Ray Tracing.** Polarization-aware tracing with thin-film inverse design via [DiffTMM](https://github.com/AI4Optics/DiffTMM).
3. **Non-Sequential Ray Tracing.** Differentiable non-sequential tracing for stray light analysis and optimization.
4. **Distributed Optimization.** Multi-GPU simulation for billion-scale ray tracing and >100k x 100k diffractive propagation.

## Community

Join our [Slack](https://join.slack.com/t/deeplens/shared_invite/zt-2wz3x2n3b-plRqN26eDhO2IY4r_gmjOw) workspace and WeChat Group (singeryang1999) to connect with our core contributors, receive the latest industry updates, and be part of our community. For any inquiries, contact Xinge Yang (<xinge.yang@kaust.edu.sa>).

## Contribution

We welcome all contributions. To get started, please read our [Contributing Guide](./CONTRIBUTING.md) or check out [open questions](https://github.com/users/singer-yang/projects/2). All project participants are expected to adhere to our [Code of Conduct](./CODE_OF_CONDUCT.md). A list of contributors can be viewed in [Contributors](./CONTRIBUTORS.md) and below:

<a href="https://github.com/vccimaging/DeepLens/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=vccimaging/DeepLens" />
</a>

## Citation

If you use DeepLens in your research, please cite the paper. See more in [History of DeepLens](./CITATION.md).

```bibtex
@article{yang2024curriculum,
  title={Curriculum learning for ab initio deep learned refractive optics},
  author={Yang, Xinge and Fu, Qiang and Heidrich, Wolfgang},
  journal={Nature communications},
  volume={15},
  number={1},
  pages={6572},
  year={2024},
  publisher={Nature Publishing Group UK London}
}
```
