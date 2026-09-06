# Real-lens camera rays for renderers

`generate_camera_rays` runs sensor-to-scene ray tracing through a DeepLens
prescription. It writes a bounded NPZ ray bundle and a metadata JSON artifact.
The renderer consumes the bundle, applies its camera pose and world-unit
conversion, and continues scene intersection, shading and light transport.
Call MCP once per batch/tile, never once per ray.

DeepLens owns lens surfaces, materials, refraction, physical aperture clipping,
sensor placement for focus, and camera-ray sampling. The renderer owns the
scene, camera extrinsics, exposure, wavelength-to-color integration, sensor
response, reconstruction filtering, and final image. A focal length or Blender
F-stop alone cannot replace the lens prescription.

## Inputs

| Argument | Meaning |
| --- | --- |
| `lens_path` | Validated workspace JSON prescription or packaged `example:` lens. The prescription supplies the focal length and physical aperture. |
| `sensor_size_mm: [W, H]` | **Active** sensor area in millimetres, after the renderer resolves sensor fit and pixel aspect. Independent horizontal and vertical pixel pitches are supported. |
| `resolution_px: [W, H]` | Full output dimensions after render-resolution scaling, each 1–65,536. These remain the full dimensions when exporting a tile. |
| `focus_distance_mm` | Required. Positive **axial** distance from the first lens surface's on-axis vertex toward the scene, or JSON `null` for infinity. Focusing moves the sensor; it does not change lens surfaces or camera pose. |
| `wavelength_nm` | Required single wavelength in nanometres, strictly between 100 and 10,000. Trace separate bundles for other wavelengths; renderer chooses spectral weights. |
| `tile_px: [x, y, W, H]` | Optional integer tile within the full image. Origin is top-left; omitted means the entire image. |
| `samples_per_pixel` | 1–256, default 4. Total `tile_width * tile_height * samples_per_pixel` must not exceed 65,536. |
| `seed` | Random seed, default 0. Use different seeds for independent sample batches. Focus is solved with a fixed seed and the library's primary wavelength, so sampling and wavelength changes do not move the sensor. |
| `subpixel` | Default `true`: sample uniformly inside each pixel. `false`: use pixel centers. |
| `pupil_scale` | 1–4, default 1: enlarge the sampled exit-pupil disk to check sampling-support convergence. This does **not** change the physical lens aperture or F-number. |

For example, after resolving the camera in Blender:

```json
{
  "lens_path": "lenses/camera.json",
  "sensor_size_mm": [36.0, 20.25],
  "resolution_px": [1920, 1080],
  "focus_distance_mm": 2000.0,
  "wavelength_nm": 550.0,
  "tile_px": [944, 524, 32, 32],
  "samples_per_pixel": 16,
  "seed": 0,
  "subpixel": true,
  "pupil_scale": 1.0
}
```

The sensor dimensions here describe a horizontal 36 mm fit at 16:9 with square
pixels. Do not pass a nominal 36 × 24 mm sensor with those dimensions unless
non-square physical pixels are intentional. Lens shift, camera tilt, film
offset and shutter time are not inputs in this version. Centered sensor
sampling is used; the example rejects Blender camera shift and render borders.

Focus breathing is part of this physical sensor-motion model. Keep focus fixed
when comparing wavelengths or sampling settings. The returned `sensor_z_mm`
records the actual sensor position for the calculation. Hold `seed` and
`samples_per_pixel` fixed across tiles: sampling uses full-image pixel indices
so changing tile boundaries does not change the rays.
The supplied sensor dimensions replace the prescription's nominal sensor for
pupil fitting as well as raster mapping. Nominal sensor metadata in the lens
file does not change the requested renderer camera.

## Output and frame

Use the tool response's `artifacts.rays_npz` path. Local paths require a shared
filesystem between the MCP process and renderer; MCP does not implicitly
transfer these arrays to another machine. Load the locally generated artifact
with `np.load(path, allow_pickle=False)`.
The file contains these arrays; `N = tile_width * tile_height * samples_per_pixel`:

| Array | Shape | Meaning |
| --- | --- | --- |
| `origins_mm` | `[N, 3]` | Ray positions at the actual object-side exit surface, after tracing all lens surfaces. These are not all at the camera origin or a common plane. |
| `directions` | `[N, 3]` | Unit directions pointing outward from the lens toward the scene, for valid rays. |
| `valid` | `[N]` bool | Successful rays that can continue in the renderer. Skip invalid rays and retain their zero contribution. |
| `weights` | `[N]` | Geometric camera integration weights, zero for invalid rays. See the estimator below. |
| `pixel_xy` | `[N, 2]` integer | Full-image pixel indices `(x, y)`, top-left origin. |
| `sample_index` | `[N]` integer | 0-based sample index within each pixel. |
| `raster_xy_px` | `[N, 2]` | Continuous full-image raster positions; pixel centers are `(x + 0.5, y + 0.5)`. |
| `metadata_json` | scalar string | Self-contained JSON contract and sampling metadata. |

Order is row, then column, then sample. Invalid entries remain present to keep
sample accounting exact; their origins/directions are not scene rays.

The frame is **camera local**, with **+X right, +Y up, −Z toward the scene**.
The origin is the first physical lens surface's on-axis vertex. The sensor lies
behind the lens at positive Z. Raster-to-physical-sensor mapping includes the
image inversion of a real lens so the resulting scene image is upright.
No camera pose or scene scale has been applied.

For column vectors and a rigid camera-to-world matrix `[R, t]`, continue with:

```python
origin_world = R @ (origin_mm * 0.001 / meters_per_world_unit) + t
direction_world = R @ direction  # unit length; no translation or distance scale
```

Translation is already in renderer world units. Place the renderer camera
object at the **front vertex**, not at the sensor or entrance pupil. If the
scene uses a different camera reference, compose the required offset on the
renderer side. Require an orthonormal proper rotation: nonuniform scale,
shear and reflection cannot be treated as optical camera pose.

Metadata includes `contract_version: "deeplens.camera_rays.v1"`, the input
camera/sampling values, `sensor_z_mm`, `pupil_center_z_mm`, `pupil_radius_mm`,
and `pupil_area_pdf_per_mm2`. Positions in metadata use the same front-vertex
frame. Retain this metadata when moving arrays between applications.

## Weights, validity and limitations

The sampler draws uniformly over an estimated exit-pupil disk. With disk area
`A`, axial sensor-to-pupil separation `dz`, and the initial ray's sensor-normal
cosine `cos_sensor`, the geometric irradiance weight is:

```text
weight = valid * A * cos_sensor**4 / dz**2
pixel = sum(scene_radiance(ray_i) * weight_i) / samples_per_pixel
```

Use the original sample count, **including invalid rays**. Do not divide by the
number of surviving rays or normalize by the sum of weights: doing so removes
aperture and vignetting effects. Average independent batches in proportion to
their original sample counts. No-hit rays should use the renderer's environment
radiance; invalid lens rays contribute zero.

This is a geometric, lossless air-to-air camera model. The weights do not
provide coating/Fresnel losses, absorption, polarization, diffraction,
sensor spectral response, exposure calibration or shutter integration.
The fitted exit pupil is an approximate sampling domain and can miss off-axis
support. Increase `pupil_scale` and sample count together and compare converged
results; a larger disk with too few samples increases variance. Large renders
need tiled calls, sufficient samples and a renderer-side integration loop.
The current sampler requires image-side air and a finite fitted pupil on the
scene-facing side of the sensor; unsupported pupil/focus geometry is rejected.
The reported pupil-area PDF describes the launch sampling disk, not an outgoing
scene-direction PDF for bidirectional or light-tracing integrators.

## Blender example

Run `examples/blender_camera_rays.py` with **Blender's Python**. DeepLens and
PyTorch do not need to be installed inside Blender. The script uses Blender's
bundled NumPy. Run from the DeepLens checkout, or use an absolute script path:

```bash
blender scene.blend --background --python examples/blender_camera_rays.py -- \
  --describe-camera --meters-per-unit 1 --wavelength-nm 550
```

This prints `sensor_size_mm`, `resolution_px`, `focus_distance_mm` and
`wavelength_nm` for the MCP call; supply the lens and a suitably bounded tile.
Camera description requires a perspective Blender camera, avoiding implicit
conversion of an orthographic or panoramic camera into a physical lens.
Add `--focus-infinity` to request `focus_distance_mm: null`. A focus object is
resolved to axial camera depth; bone targets are rejected. Numeric focus is
converted from scene units. The camera object's origin must be placed at the
front lens vertex for this focus reference to match.

After the agent calls `generate_camera_rays`, use the NPZ artifact path:

```bash
blender scene.blend --background --python examples/blender_camera_rays.py -- \
  --bundle /path/to/camera_rays.npz --output /path/to/new_normals.exr \
  --meters-per-unit 1
```

`--meters-per-unit 1` explicitly means one Blender unit is one metre. With
metric/imperial scene units, omitting the flag uses `scene.unit_settings.scale_length`.
With unit system `NONE`, the flag is required. The script validates the bundle
and rigid camera pose, transforms rays using `camera.matrix_world`, and
continues with `scene.ray_cast`. It writes a tile-sized **linear EXR of weighted
world-normal colors**, with black environment; this is a geometric diagnostic.
Dim values are expected from physical camera integration weights. It does not
apply exposure, Cycles material shading, indirect lighting or denoising. It
preserves existing output files and does not save or change the `.blend` scene.

Blender object-local cameras point along −Z, so these NPZ rays need no axis
conversion before `camera.matrix_world`. Cycles **OSL custom cameras** use +Z
forward instead; reflect Z for both position and direction when adapting this
contract to that shader interface, and let Cycles apply the pose once.
[Blender camera conversion source](https://github.com/blender/blender/blob/v5.1.2/intern/cycles/blender/camera.cpp#L283-L309)

Stock Cycles does not automatically load this NPZ as its camera. Its supported
custom-camera interface is OSL, which outputs camera-space position, direction
and throughput; integrating a sampled ray bundle into a production renderer
requires a camera plugin/adapter matching that renderer's sampling interface.
The separate `deeplens-blender` project uses OSL lens tracing and is a different
integration path. Do not substitute its +Z OSL coordinates for these −Z rays.
[Blender custom camera manual](https://docs.blender.org/manual/en/5.1/render/cycles/osl/camera.html)

The example's sensor fit follows Cycles' active-sensor calculation, including
the `AUTO` use of sensor width and pixel aspect.
[Blender sensor fit source](https://github.com/blender/blender/blob/v5.1.2/intern/cycles/blender/camera.cpp#L474-L503)
Scene intersection uses the documented world-space API.
[Blender Scene.ray_cast API](https://docs.blender.org/api/5.2/bpy.types.Scene.html#bpy.types.Scene.ray_cast)

Run the standalone Blender regression from the checkout with:

```bash
blender --background --factory-startup --python-exit-code 1 --python test/blender_camera_bridge_check.py
```

It checks active sensor extraction, a translated/rotated camera, mm conversion,
invalid-sample averaging, and output preservation using a temporary diagnostic EXR.
