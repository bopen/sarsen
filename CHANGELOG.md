# Changelog

## 0.9.7 (2026-12-31)

### New features

- Add the `burst_id` argument to `Sentinel1SarProduct` to process a single SLC IW burst.
- Select a single SLC IW burst by position with a `measurement_group` like `IW1/VV/3`.
- Add the abstract `OrbitInterpolator` class; `SarProduct.orbit_interpolator()`
  returns the best one for the product.
- Warn when the DEM has no vertical CRS, as its heights are taken as heights over the ellipsoid,
  and raise a clear error when it has no CRS.
- Support Python 3.15.

### Breaking changes

- `SarProduct` subclasses need to define `orbit_interpolator()` and `geospatial_bounds()`,
  `state_vectors()` is not used anymore. `GroundRangeSarProduct` subclasses also need to
  define `slant_range_to_ground_range()`.
- `OrbitPolyfitInterpolator.position()`, `velocity()` and `acceleration()` need
  an explicit time; `azimuth_time_range()` is removed.
- Remove the misspelled `OrbitPolyfitIterpolator` alias.
- Remove the `lab` extra: `pip install sarsen[lab]` no longer works.
- Replace `typer` with `click`, already required by `dask` and `rasterio`, for the
  `sarsen` command: the commands, arguments and options are the same, the help, now
  documenting the arguments and the options, and the errors are plain text.
- Let PROJ download the grids needed to convert geoid heights to ellipsoid heights, unless
  `PROJ_NETWORK=OFF` is set. Without the grids the DEM heights were silently left
  unconverted; now a failed download is an error.

### Bug fixes

- Fix the random slowdowns and high memory use of the radiometric terrain correction, mostly
  on GRD products. Interpolations with *xarray* later in the same process could be slow too.
- Fix the infinite values in the radiometric terrain correction where the simulated image is
  zero, they are now missing values.
- `sarsen stc` does not write an additional `GTC.tif` anymore.
- Fix the error in the terrain corrections with `--enable-dask-distributed`.
- Raise a clear error in the radiometric terrain correction when the chunks are too small or
  disabled, it suggests to use a larger DEM or another chunk size.
- Fix the error in `Sentinel1SarProduct.product_info()` for a single burst of products without
  burst ids, older than IPF 3.40: `burst_id` is now `-1`.
