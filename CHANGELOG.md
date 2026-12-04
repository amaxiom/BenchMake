# Changelog 

## 1.1.3 (2026-12-05)

Row selection is unchanged from 1.1.2 for valid inputs. The one exception is that a different copy of an exact duplicate row can be used, because ties are now sorted stably. For sequential data, strings with the same character counts count as duplicates.

### Fixed: wrong results in 1.1.2

- A1: `return_indices=True` now returns positions in your data. In 1.1.2 it returned positions in the internal sorted order, so applying the indices to your data selected an essentially random subset.
- A2: Sequential splits with `return_indices=False` now keep each string with its own label. In 1.1.2 the strings and labels were sorted in different orders.

### Fixed: reproducibility and side effects

- B1: `partition` no longer resets the global NumPy or CuPy random state.
- B2: The device is chosen for each call. One large data set no longer switches later calls in the same process to the CPU.
- B3: The GPU out-of-memory fallback no longer crashes.
- R2: Importing BenchMake prints nothing. Falling back from the GPU to the CPU issues a `RuntimeWarning`.
- R3: Row hashing works on FIPS-enabled Python builds. The hashes are unchanged.

### Changed: input checks

- B5: `test_size` must be a real number strictly between 0 and 1. Values such as 0 or -0.2 used to return one test row without an error.
- B6: NaN or infinity in `X`, including values too large for float32, now raises `ValueError`. These inputs used to give a meaningless split without an error.
- I2: List input now works for image and graph data.
- I3: Sequential data can be a list, tuple, Pandas Series or 1-D NumPy array of strings.
- I4: `y=None` is accepted. `y_train` and `y_test` are then `None`.
- I5: `X` and `y` of different lengths raise a clear error.
- I6: A 1-D tabular array is treated as one feature.
- I7: Non-numeric columns raise an error that names them.
- I8: `n_jobs=None` means 1, and invalid values raise a clear error.
- I9: The error for an unknown `data_type` lists the allowed values.
- List input for tabular or signal data no longer crashes the GPU memory estimate.

### Performance

- P1: The CPU distance step keeps its temporary arrays to about 256 MB per worker. The GPU distance step is not limited in this way.
- P2: The selection loop no longer rebuilds a list on every step.

### Package and documentation

- I10: Added `benchmake.__version__`.
- I11: Documented that BenchMake always runs 200 NMF updates and that the `tol` argument is unused.
- K1: Corrected the package description and keywords.
- K2: Raised the setuptools requirement to support the licence field, and declared the licence file.
- K3: BenchMake now requires Python 3.9 or later. Dependency minimums are numpy 1.24.4, pandas 1.5.3, scikit-learn 1.2.2 and joblib 1.2.0.
- K4: Added project URLs.
- K5: Corrected the README on return types, device behaviour and supported Python versions, and added a note for 1.1.2 users.
- M1: The README now describes how test rows are chosen, as measured. They are almost exactly the rows with the smallest norm after min-max scaling, not a spread of extreme points. Selection itself is unchanged.
- K6: Corrected `CITATION.cff`, with the Zenodo concept DOI for the software and the journal article as the preferred citation.
- K7: Integration tests are now separate and run on demand. CI tests Python 3.9, Python 3.13 and the oldest supported dependencies.
- K8: Updated the source file header.
- K9: Text files now use LF line endings.
- K10: The unit tests now cover every line and branch of the package on a machine without a GPU. The GPU code is tested with a NumPy-backed stand-in for CuPy, and must give exactly the CPU results.

### Known issues

- The test set size can be one row too large because of floating-point rounding: `test_size=0.07` with 100 samples gives 8 rows.
- A NumPy `float32` `test_size` can give a different row count on NumPy 1 and NumPy 2. Pass a Python float.
- GPU and CPU splits can differ by a few rows, and a GPU is used automatically when one is available.
- DataFrames and multi-dimensional arrays are not returned in their original form. Use `return_indices=True` to keep them.
