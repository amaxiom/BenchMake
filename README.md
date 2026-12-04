# BenchMake
## Turn any Scientific Data Set into a Reproducible Benchmark
 
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyPI version](https://badge.fury.io/py/benchmake.svg)](https://pypi.org/project/benchmake/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18653594.svg)](https://doi.org/10.5281/zenodo.18653594)
[![Coverage](https://img.shields.io/badge/coverage-100%25-22a884.svg)](https://github.com/amaxiom/BenchMake/tree/main/tests)

BenchMake is a Python package that partitions a data set into train/test splits using **archetypal analysis**. It runs a fixed-seed, multiplicative-update NMF with one component per test row, computes the distance from each scaled row to each NMF component, and assigns each component its nearest unused row. Those rows become the test set (or optionally just the test **indices**). BenchMake supports **GPU acceleration** via **CuPy** (if available), or automatically falls back to CPU-based NumPy. 

> **Note for 1.1.2 users.** Version 1.1.2 has two bugs that give wrong results. Both are fixed in 1.1.3.
>
> - `return_indices=True` returned positions in BenchMake's internal sorted order, not positions in your data. Applying those indices to your data selects an essentially random subset rather than the BenchMake test set. This affects every data type.
> - `data_type='sequential'` with `return_indices=False` paired each string with another row's label.
>
> The arrays returned with `return_indices=False` for tabular, image, signal and graph data were correct. If you used either affected path, please re-run those results with 1.1.3 or later. See the [changelog](https://github.com/amaxiom/BenchMake/blob/main/CHANGELOG.md).

## Table of Contents

1. [Features](#features)  
2. [Installation](#installation)  
3. [Quick Start](#quick-start)  
4. [Usage](#usage)  
   - [Partitioning Tabular Data](#partitioning-tabular-data)  
   - [Partitioning Images](#partitioning-images)  
   - [Partitioning Sequential Data](#partitioning-sequential-data)  
   - [Partitioning Signal Data](#partitioning-signal-data)  
   - [Partitioning Graph Data](#partitioning-graph-data)  
   - [What `partition` Returns](#what-partition-returns)  
5. [Implementation](#implementation)
   - [Parallelism & GPU Acceleration](#parallelism--gpu-acceleration)  
   - [Reproducibility](#reproducibility)  
   - [Algorithmic Details](#algorithmic-details)  
   - [Known Limitations](#known-limitations)  
6. [Acknowledgements](#acknowledgments)
   - [License](#license)  
   - [Citation](#citation) 


## Features

- **NMF-Based Partitioning**  
  Forms the test set from an NMF of the min-max scaled data. In practice, the selected rows lie close to the corner where every feature is at its minimum: across five scikit-learn data sets and three test sizes, 93 to 100 percent of test rows (99.3 percent overall) were among the k rows with the smallest norm after scaling. The test set is therefore not a spread of extreme points.

- **Multi-Domain Support**  
  BenchMake handles:
  - **Tabular** structured data (NumPy arrays, Pandas DataFrames)  
  - **Image** data (multi-dimensional arrays)  
  - **Sequential** data (strings, text)  
  - **Signal** data (time-series, audio, sensor arrays)  
  - **Graph** data (node-feature matrices)

- **Deterministic**  
  Fixed random seeds and consistent initialization give the same split every time for the same data and split size on the same device, regardless of row order. BenchMake does not change your global random state.

- **Automatic Batch Size**  
  Dynamically chooses a batch size for distance computations based on the data size and number of CPU jobs available.

- **Optional Return of Indices**  
  Users can obtain either `(X_train, X_test, y_train, y_test)` **or** `(Train_indices, Test_indices)` for maximum flexibility.

---

## Installation

BenchMake requires Python 3.9 or higher. To install via pip:

```bash
pip install benchmake
```

**Optional**: For GPU support, install [CuPy](https://docs.cupy.dev/en/stable/install.html) appropriate to your CUDA version. Install CuPy separately if you require this capability, making sure it is compatible with your CUDA installation too. If CuPy is not found or no compatible GPU exists, BenchMake uses the CPU. If CuPy and a compatible GPU are present, BenchMake uses the GPU automatically, and GPU splits can differ slightly from CPU splits (see [Reproducibility](#reproducibility)).

---

## Quick Start

```python
from benchmake import BenchMake
import numpy as np

# Sample data: 1000 samples, 20 features
X = np.random.rand(1000, 20)
y = np.random.randint(0, 5, size=1000)

# Instantiate BenchMake with 4 parallel CPU jobs
bm = BenchMake(n_jobs=4)

# Partition the data into train/test using 20% test split
X_train, X_test, y_train, y_test = bm.partition(
    X, 
    y, 
    test_size=0.2, 
    data_type='tabular', 
    return_indices=False
)

print("Train size:", len(X_train), "Test size:", len(X_test))
```

---

## Usage

### Partitioning Tabular Data

When tabular data is provided (as a NumPy array, Pandas DataFrame, or list), BenchMake first converts it to a consistent NumPy array (if it isn’t already) so that all numerical operations are performed in float32. Next, it reorders the data rows deterministically by computing a stable hash (using the MD5 algorithm) for each row. This guarantees that the same data, regardless of the original row order, produces the same sorted order. BenchMake then applies a min-max scaling to the data before partitioning. BenchMake returns either four splits (`X_train, X_test, y_train, y_test`) or, if requested, just the lists of indices for the training and testing sets. A NumPy array keeps its dtype and a list stays a list, while a DataFrame comes back as a float32 NumPy array. See [What `partition` Returns](#what-partition-returns).

Assume you have `(X, y)` in either a NumPy array or a Pandas DataFrame/Series. Just specify `data_type='tabular'`:

```python
X_train, X_test, y_train, y_test = bm.partition(
    X, 
    y, 
    test_size=0.2, 
    data_type='tabular',
    return_indices=False
)
 
Train_indices, Test_indices = bm.partition(
    X, 
    y, 
    test_size=0.2, 
    data_type='tabular',
    return_indices=True
)
```

### Partitioning Images

For image data, BenchMake expects input in the form of a multi-dimensional array, DataFrame or nested list, where each image is typically structured as (`n_samples`, `height`, `width`, `channels`). It first converts the data to a float32 NumPy array (if it isn’t already) and then flattens each image (`n_samples, height*width*channels`) into a one-dimensional vector so that every image is represented as a row vector. The rows are then reordered deterministically using the stable hashing strategy. The images (now as 1D vectors) are min-max scaled, and the data is partitioned. BenchMake returns either the training and testing subsets as float32 NumPy arrays of flattened images or the corresponding indices if the user has requested that mode. To restore the image shape, use `X_test.reshape(-1, height, width, channels)`, or use the indices to take rows from your original array.

```python
# Suppose X is shape (n_samples, height, width, channels)
X_train, X_test, y_train, y_test = bm.partition(
    X, 
    y, 
    test_size=0.2, 
    data_type='image',
    return_indices=False
)
 
Train_indices, Test_indices = bm.partition(
    X, 
    y, 
    test_size=0.2, 
    data_type='image',
    return_indices=True
)
```

### Partitioning Sequential Data

BenchMake handles sequential data such as text strings, SMILES strings, or DNA sequences by first taking the provided list, tuple, Pandas Series or 1-D NumPy array of strings and converting each sequence into a numerical (vector) representation using a character-level `CountVectorizer`. This transformation results in a two-dimensional NumPy array (float32) where each row corresponds to the numeric representation of a sequence. The rows of this numeric representation are then deterministically reordered via the stable hash. BenchMake then applies min-max scaling and partitions the data. Finally, the original sequences are re-ordered using the same hash order, and BenchMake returns either the full training and testing splits (the sequences as lists of strings) or the indices of the splits if that is requested.

For sequences or text:

```python
sequences = ["ACGTG", "GGTTA", "TTACG", ...]  # e.g., list of strings
# sequences can also be SMILEs, e.g., ["CCO", "c1ccccc1", "CC(=O)O",  ...]
y = [label1, label2, ...]  # labels

X_train, X_test, y_train, y_test = bm.partition(
    sequences, 
    y, 
    test_size=0.2,
    data_type='sequential',
    return_indices=False
)
 
Train_indices, Test_indices = bm.partition(
    sequences, 
    y, 
    test_size=0.2, 
    data_type='sequential',
    return_indices=True
)
```

### Partitioning Signal Data

For signal data such as time series, audio signals, or sensor outputs BenchMake first ensures that the data is represented as a consistent float32 NumPy array. If the signals are provided in a multi-dimensional format (for example, if each signal has multiple channels or timepoints arranged in a 3D array), they are flattened so that each signal becomes a single row vector. Once in this unified 2D format, the rows are deterministically sorted using a stable hashing method. After min-max scaling BenchMake partitions the data.  BenchMake returns either the resulting training and testing data as float32 NumPy arrays with each signal flattened to one row (a 2-D list stays a list) or simply the lists of indices for each split.

Signal data (time-series, audio, sensors) can be 2D `(n_signals, n_features)` or 3D `(n_signals, length, channels)`:

```python
X_train, X_test, y_train, y_test = bm.partition(
    X, 
    y, 
    test_size=0.2,
    data_type='signal',
    return_indices=False
)
 
Train_indices, Test_indices = bm.partition(
    X, 
    y, 
    test_size=0.2, 
    data_type='signal',
    return_indices=True
)
```
### Partitioning Graph Data

When dealing with graph data, BenchMake assumes that the user provides a node-feature matrix where each row represents a node and each column represents a feature (this can be in a Pandas DataFrame, NumPy array, or list format). If necessary, the multi-dimensional input is first converted into a two-dimensional float32 array (by flattening any extra dimensions). Stable hashing is applied to the rows to reorder the data, and following min-max scaling, BenchMake partitions the data based on the nodes. The final output will be either the training and testing splits as float32 NumPy arrays with one row per node or, if specified by the user, the lists of indices corresponding to these splits.

If you have a node-feature matrix `(n_nodes, n_features)`, treat it as `data_type='graph'`:

```python
X_train, X_test, y_train, y_test = bm.partition(
    X_node_features, 
    node_labels, 
    test_size=0.2,
    data_type='graph',
    return_indices=False
)
 
Train_indices, Test_indices = bm.partition(
    X_node_features, 
    node_labels, 
    test_size=0.2, 
    data_type='graph',
    return_indices=True
)
```

### What `partition` Returns

With `return_indices=True`, BenchMake returns `(train_indices, test_indices)`: two sorted lists of integer positions in your input, so `X[test_indices]` (or `X.iloc[test_indices]`) is the test set. Use this mode to keep your original container, dtype, shape and index.

With `return_indices=False`, BenchMake returns `(X_train, X_test, y_train, y_test)`:

| `data_type` | `X` provided as | `X_train` and `X_test` returned as |
|---|---|---|
| `tabular` | NumPy array | NumPy array with the same dtype |
| `tabular` | Pandas DataFrame | float32 NumPy array (column names and index are not kept) |
| `tabular` | list of rows | list of rows |
| `image` | array, DataFrame or nested list | float32 NumPy array, one flattened image per row |
| `signal` | array, DataFrame or 3-D list | float32 NumPy array, one flattened signal per row |
| `signal` | 2-D list | list of rows |
| `graph` | array, DataFrame or nested list | float32 NumPy array, one node per row |
| `sequential` | list, tuple, Series or 1-D array of strings | list of strings |

`y_train` and `y_test` keep the type of `y`: a NumPy array, a list, or a Pandas Series or DataFrame. A Pandas index is reset to `0..n-1`. If `y` is `None`, both are `None`.

Rows in these four outputs are aligned with each other, but they are in BenchMake's internal hash order rather than your original order.

BenchMake raises a clear error if `test_size` is not strictly between 0 and 1, if `X` and `y` have different lengths, if `X` contains non-numeric values, or if `X` contains NaN or infinity (including values too large for float32). Impute or remove these values first.

## Implementation

### Parallelism & GPU Acceleration

CPU Parallelism:  
BenchMake uses Python’s [joblib](https://joblib.readthedocs.io/) for parallelizing the **distance** computations only.  
The main NMF loop is effectively single-threaded from Python’s perspective, though an optimized BLAS library (MKL/OpenBLAS) can provide multi-threaded matrix multiplication.

GPU Acceleration:  
If [CuPy](https://docs.cupy.dev/) is installed and you have a CUDA-capable GPU, BenchMake calls GPU code for the NMF factorization and distance calculations.  
If the estimated memory does not fit on the GPU, or the GPU runs out of memory, BenchMake issues a `RuntimeWarning` and uses the CPU for that call. The next call checks the GPU again.

Batch Size:  
Automatically chosen to balance memory usage and overhead. You can control the number of CPU jobs via `n_jobs` when creating `BenchMake(n_jobs=4)`. Use `BenchMake(n_jobs=-1)` to access all available processors.

Important: Because most of the work is in the NMF loop, you may not see dramatic multi-CPU speedups unless you rely on a multi-threaded NumPy/BLAS or CuPy on GPU.



### Reproducibility

Repeated calls with the same data and `test_size` on the same device return the same split. On the CPU, splits were identical across MKL and OpenBLAS builds of NumPy, BLAS thread counts and `n_jobs` settings in the project's reference cases.

**GPU and CPU splits are not guaranteed to match.** In 12 reference cases they differed in 9, by 1 to 4 test rows (95 to 100 percent of rows shared). GPU runs repeat exactly on the same machine. Because BenchMake uses a GPU automatically when one is available, installing CuPy can change your splits. To force the CPU, hide the GPU before importing BenchMake:

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from benchmake import BenchMake
```

Record the device alongside any split you publish.

### Algorithmic Details

1. NMF (Multiplicative Update):  
BenchMake performs a basic multiplicative-update NMF with a fixed random seed for determinism. The number of components is equal to the desired **test set size** (i.e., `ceil(n_samples * test_size)`).

2. Test Row Selection:  
After NMF, BenchMake orders the `k` rows of H by the variance of the matching W column, computes the distance from each scaled sample to each row of H, and assigns each row of H its nearest unused sample. The rows of H are usually much smaller than the data rows (median row norm 0.03 to 0.29, against 1.0 to 3.9 for the scaled data, in the five scikit-learn data sets mentioned under Features), so these distances are close to each sample's own norm.

3. Stable Hash Sorting:  
BenchMake reorders all data by a hash of each row’s bytes to ensure that identical data yields identical partitions no matter the input order. This ensures strict determinism.



### Known Limitations

Scaling:  
Because `k ~ O(n)` (for a constant fraction test size) and factorization and distances (d) each scale approximately as `O(n² d)`, BenchMake can become slow for very large data sets.  BenchMake is not a fast alternative to random splits, it is a better alternative; delivering reproducible, and more challenging testing sets.

Limited Parallelism:  
The NMF step is effectively single-threaded except for what is inherent in BLAS. Only the distance computations are joblib-parallelized. GPU usage (if available) provides a bigger speedup for NMF and distance steps.

Memory Consumption:  
For large `n`, or if `test_size` is large, memory usage can be significant. BenchMake estimates GPU memory usage and uses the CPU if it is insufficient. On the CPU, the distance step keeps its temporary arrays to about 256 MB per worker. The GPU distance step has no such limit.

Test Set Size:
The test set has `ceil(n_samples * test_size)` rows, computed in floating point. Rounding error can add one row: `test_size=0.07` with 100 samples gives 8 test rows. Pass `test_size` as a Python float, because a NumPy `float32` value can give a different count on NumPy 1 and NumPy 2.

Duplicate Rows:
Rows are ordered by content, so exact duplicates are interchangeable. Both copies of a duplicated row can land in the test set, and which copy is chosen can depend on input order. For sequential data, strings with the same character counts are duplicates, because character order is not used.

Simplicity Over Customization:
BenchMake does not expose advanced NMF algorithms (such as HALS or block-coordinate). The code may be extended to accommodate more sophisticated or distributed approaches in the future.


## Acknowledgments

### License

The project is distributed under an MIT License.

This software is provided 'as-is', without any express or implied warranty. Use at your own risk.

### Citation

Amanda S. Barnard, "BenchMake: Turn Any Scientific Data Set into a Reproducible Benchmark", Machine Learning: Science and Technology 6, 030502 (2025). Preprint: arXiv:2506.23419.

```bibtex
@article{Barnard2025BenchMake,
  title={BenchMake: turn any scientific data set into a reproducible benchmark},
  author={Amanda S. Barnard},
  journal={Machine Learning: Science and Technology},
  year={2025},
  volume={6},
  pages={030502},
  doi={10.1088/2632-2153/adf810}
}
```

```bibtex
@software{barnard_2026_18653595,
  author={Barnard, Amanda},
  title={BenchMake},
  year={2026},
  publisher={Zenodo},
  version={1.1.2},
  doi={10.5281/zenodo.18653595}
}
```

The software entry above is for version 1.1.2. To refer to all versions, use the concept DOI [10.5281/zenodo.18653594](https://doi.org/10.5281/zenodo.18653594). Changes in each release are listed in the [changelog](https://github.com/amaxiom/BenchMake/blob/main/CHANGELOG.md).

Happy BenchMaking! 
