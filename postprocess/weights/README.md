# FRE conservative exchange grids

The reference is `login01:/data/yyq/data01/mls/test_analysis/c192_merge_posh.csh`. Each weight file contains FRE's original one-based tile and cell indices, double-precision intersection areas in m², and the longitude/latitude centers and bounds from the corresponding FRE output. Compression is lossless. The global attributes record the source mosaic, six tile-grid checksums, FRE executable and raw exchange-grid checksum.

The paths in the last two columns are relative to `/data/yyq/data01/mls/test_analysis` on login01. The grid sizes follow the switch in the reference script.

| Source | Longitude × latitude | Overlaps | Reference exchange grid | Coordinate source |
|---|---:|---:|---|---|
| C48 | 144 × 72 | 50,624 | `data/ac/rk2c48_5/fregrid_remap_file.nc` | `data/ac/rk2c48_5/atmos_4xdaily.nc` |
| C96 | 360 × 180 | 256,864 | `data/case2/c96/fregrid_remap_file.nc` | `data/case2/c96/licom_2000_12.nc` |
| C192 | 720 × 360 | 1,035,962 | `data/vistest/10000/fregrid_remap_file.nc` | `data/vistest/10000/post_data/licom_2002_01.nc` |
| C384 | 1536 × 768 | 4,453,280 | `data/ac/rk2c384_0/post_data/fregrid_remap_file.nc` | `data/ac/rk2c384_0/atmos_4xdaily.nc` |

For each row, these commands rebuild the arrays needed by `postprocess/regrid.py` from the archived exchange grid and global output using NCO. Set `raw` and `global` to the two corresponding file paths. Set `out` to a new filename in a working directory.

```bash
ncks -O -4 -L 4 -v tile1,tile1_cell,tile2_cell,xgrid_area "$raw" "$out"
ncks -A -v grid_xt,grid_yt,grid_xt_bnds,grid_yt_bnds "$global" "$out"
```

To regenerate overlap geometry from the C192 mosaic, start in a new directory on login01 with Intel 2021.3.0, HDF5 1.12.0 and NetCDF 4.7.4 loaded. The file given to `--remap_file` must be new for FRE to compute the areas. Set `src` to the base name of the six input tiles, with no `.tileN.nc` suffix.

```bash
root=/data/yyq/data01/mls/test_analysis
fre=/data/yyq/anbo_test/Post_dir/5_regrid/FRE-NCtools/tools/fregrid/fregrid
src="$root/data/vistest/10000/licom_2002_01"
"$fre" --input_mosaic "$root/merge/C192_LICOM/C192_mosaic_merge.nc" \
    --input_file "$src" --output_file global --scalar_field h0 \
    --interp_method conserve_order1 --nlon 720 --nlat 360 \
    --remap_file fregrid_remap_file
```

For the other resolutions use the matching `merge/C<N>_LICOM/C<N>_mosaic_merge.nc`, tile data, and target dimensions from the table. FRE identifies a source cell by `tile1, tile1_cell[:,0], tile1_cell[:,1]` (tile, i, j). The native LICOM NetCDF uses the same axis order while the original six FRE tile files store their planes in (j, i) order.
