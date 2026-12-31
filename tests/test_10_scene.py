import os
import pathlib

import numpy as np
import pytest
import xarray as xr

from sarsen import scene

DATA_PATH = os.path.join(os.path.dirname(__file__), "data")


def test_open_dem_raster_no_vertical_crs() -> None:
    dem_path = os.path.join(DATA_PATH, "Lazio-30m-DEM.tif")

    with pytest.warns(UserWarning, match="no vertical CRS"):
        scene.open_dem_raster(dem_path)


def test_open_dem_raster_no_crs(tmp_path: pathlib.Path) -> None:
    dem_path = str(tmp_path / "dem.tif")
    xr.DataArray(np.zeros((2, 2)), dims=("y", "x")).rio.to_raster(dem_path)

    with pytest.raises(ValueError, match="has no CRS"):
        scene.open_dem_raster(dem_path)


def test_convert_to_dem_3d(dem_raster: xr.DataArray) -> None:
    res = scene.convert_to_dem_3d(dem_raster)

    assert res.dims == ("axis", "y", "x")
    assert res.name == "dem_3d"
    assert res.sel(x=12.5, y=42, method="nearest")[2] == 17.0


def test_transform_dem_3d(dem_raster: xr.DataArray) -> None:
    dem_3d = scene.convert_to_dem_3d(dem_raster)

    # from height over the geoid to height over the ellipsoid
    res = scene.transform_dem_3d(dem_3d, dem_3d.rio.crs, "EPSG:4979")

    assert res.dims == ("axis", "y", "x")
    # this assert fails if PROJ cannot find or download the EGM96 geoid grid
    assert abs(res.sel(x=12.5, y=42, method="nearest")[2] - 65.613) < 0.001

    expected = [4634523.742, 1027449.178, 4245647.74]

    # from geographic to geocentric (ECEF)
    res = scene.transform_dem_3d(dem_3d, dem_3d.rio.crs, "EPSG:4978")

    assert res.dims == ("axis", "y", "x")
    assert np.allclose(
        res.sel(x=12.5, y=42, method="nearest"), expected, rtol=0, atol=0.001
    )


def test_compute_dem_oriented_area(dem_raster: xr.DataArray) -> None:
    dem_3d = scene.convert_to_dem_3d(dem_raster)

    res = scene.compute_dem_oriented_area(dem_3d)

    assert set(res.dims) == {"axis", "y", "x"}
    assert res.name == "dem_oriented_area"
