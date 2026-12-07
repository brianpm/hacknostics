# hacknostics

Some atmospheric diagnostics, focused on analysis of CESM.

The repo is organized into Notebooks, utilities (`util`), and notes (`docs`). 

## Examples
This is now the main feature of hacknostics: Python versions of the [NCL Applications](https://www.ncl.ucar.edu/Applications/) gallery.
Each example shows the computation with several libraries (UXarray, xarray, numpy; pandas and polars for tabular data) and two plots,
one resembling NCL's and one meant to be better.

- [examples/README.md](examples/README.md): setup, progress and the list of examples
- [examples/NOTES.md](examples/NOTES.md): design rules, workflow, lessons learned and next steps

```sh
mamba env create -f environment.yml && mamba activate hacknostics
```

## Notebooks

Example applications are shown in these Notebooks.

- `vertical_cross_section_example` shows how to make a vertical cross section on pressure levels.
- `dev_metadata_decorator` is in development, but shows how one might design a decorator to a function that will preserve metadata.
- `Regrid_with_xesmf` is an example that shows horizontal regridding using xesmf as well as simple interpolation to pressure levels that uses Numpy's `interp` along with just-in-time compilation using Numba.

## util

The `util` directory contains `.py` files that have useful functions or provide command line interfaces. See the README in that directory for detailed descriptions.


