# SimpleFPM

SimpleFPM is a compact Python package for simulating Fourier ptychographic
microscopy (FPM) measurements. It provides a differentiable PyTorch forward
model together with explicit microscope configuration, sensor-noise simulation,
and Zernike aberration weight generation.

The package is designed for research workflows that need a small, inspectable
FPM implementation without a larger microscopy framework.

## Features

- Fourier-domain FPM intensity simulation for arbitrary LED arrangements
- Regular-grid and explicit-position LED configurations
- Physical configuration in millimetres and micrometres
- Automatic calculation of sensor and high-resolution sample shapes
- Binary objective pupil generation
- Phase-aberrated pupils using Noll-indexed Zernike weights
- Differentiable shot and quantization noise using straight-through estimators
- CPU and CUDA execution through PyTorch
- Strict validation of tensor shapes, devices, dtypes, and physical parameters

## Package structure

The package is split into four focused modules:

- `simple_fpm.config` defines `LEDConfiguration` and `SimpleFPMConfig`.
- `simple_fpm.model` defines `SimpleFPMicroscope` and the image-resizing helper.
- `simple_fpm.noise` defines the functional and module-based sensor-noise APIs.
- `simple_fpm.zernike` defines aberration weight sampling and normalization.

The main classes and functions are also exported directly from `simple_fpm`.

## Installation

The project uses Poetry for dependency management and packaging. From the
project directory, install the locked dependencies with `poetry install`.

Runtime dependencies are:

- Python 3.11–3.14
- NumPy
- PyTorch 2.7.1
- zernike 0.0.32

Pytest is included as a development dependency.

## Model conventions

### Coordinates and units

LED positions are expressed as `[x, y, z]` in millimetres. Sample sizes, sensor
pixel sizes, and illumination wavelength are expressed in micrometres.
Wavevectors and spatial-frequency steps are represented in inverse
micrometres.

Image tensors use `[height, width]`, while physical transverse coordinates and
wavevectors use `[x, y]`.

### Forward model

The microscope accepts a real-valued, two-dimensional high-resolution object
amplitude. The object must cover the configured sample field of view and match
the shape reported by `required_high_resolution_shape()`.

For every active LED, the model:

1. Computes the centred Fourier transform of the object.
2. Selects the frequency window shifted by the LED illumination wavevector.
3. Applies the objective pupil, optionally including Zernike phase aberrations.
4. Transforms the field to the sensor plane.
5. Returns the squared field magnitude as intensity.

The output shape is `[number_of_leds, sensor_height, sensor_width]`.

### Zernike aberrations

Zernike weights are one-dimensional floating-point tensors measured in waves.
The pupil phase is generated from Noll-indexed modes. The weight generator
suppresses piston and tilt, applies mode-dependent damping, and normalizes the
result to the requested coefficient norm.

### Noise model

The sensor-noise layer applies exposure scaling, Poisson shot noise, finite-bit
quantization, and clipping to the interval `[0, 1]`. Straight-through
estimators preserve useful gradients through the stochastic sampling and
rounding operations.

Exposure scales may be scalar or tensor-valued, enabling separate exposure
settings across measurement channels or batches.

## Development

Use `poetry check --lock` to validate the project metadata and lockfile. Tests
can be run with `poetry run pytest` once test modules are present.

The implementation deliberately validates inputs with assertions. Callers are
expected to provide finite floating-point tensors with matching devices and
dtypes and physically valid positive configuration values.
