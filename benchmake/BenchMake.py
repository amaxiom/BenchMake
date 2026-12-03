#BenchMake
#(c) 2025, Prof Dr Amanda S Barnard PhD DSc
# Version 1.1.3

import decimal
import numbers
import os
import math
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import CountVectorizer
import hashlib

# Attempt to import CuPy for GPU computations and check GPU compatibility.
# Importing this module prints nothing. A call that has to fall back from the
# GPU to the CPU issues a RuntimeWarning.
try:
    import cupy as cp
    # Check if at least one CUDA-capable device is available
    if cp.cuda.runtime.getDeviceCount() > 0:
        try:
            from cupy.cuda import Device
            device = Device(0)  # Use the first device
            _ = device.compute_capability  # Verify compatibility
            gpu_available = True
        except cp.cuda.runtime.CUDARuntimeError:
            cp = None
            gpu_available = False
    else:
        cp = None
        gpu_available = False
except Exception:  # CuPy missing, or failing to initialise: use the CPU
    cp = None
    gpu_available = False

# Upper bound on the temporary arrays one CPU worker holds for the distance step.
_MAX_DISTANCE_TEMP_BYTES = 256 * 1024 ** 2
# np.linalg.norm holds the difference tensor, its conjugate and their product at once.
_DISTANCE_TEMP_COPIES = 3
# NMF updates per factorization. Part of the method: changing it changes splits.
_NMF_ITERATIONS = 200


def _gpu_usable():
    """True if CuPy imported and found a compatible device."""
    return bool(gpu_available) and cp is not None


class NMF:
    """
    Non-negative matrix factorization by multiplicative updates.

    Every run performs exactly max_iter updates. There is no early stopping,
    because stopping early would change which rows are selected. BenchMake
    always uses 200 updates; the max_iter default of 1000 applies only when
    this class is used directly. tol is accepted for backward compatibility
    and is unused.
    """

    FIXED_RANDOM_STATE = 42  # Fixed seed for determinism

    def __init__(self, n_components, max_iter=1000, tol=1e-4, random_state=FIXED_RANDOM_STATE):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit_transform(self, X, use_gpu=None):
        """
        Fit the NMF model to X (in FP32) and return the factorized matrices (W, H).

        use_gpu selects the device for this call. None means use the GPU if
        one is available. If the GPU runs out of memory, the factorization
        restarts on the CPU from X, which stays on the host throughout.
        """
        if use_gpu is None:
            use_gpu = _gpu_usable()
        if not use_gpu:
            return self._fit_transform_cpu(X)
        try:
            return self._fit_transform_gpu(X)
        except cp.cuda.memory.OutOfMemoryError:
            warnings.warn(
                "GPU out of memory during NMF. Falling back to the CPU for this call.",
                RuntimeWarning, stacklevel=2,
            )
        # Outside the handler, so the failed attempt's GPU arrays are released.
        cp.get_default_memory_pool().free_all_blocks()
        return self._fit_transform_cpu(X)

    def _fit_transform_gpu(self, X):
        # A local generator leaves the caller's global CuPy random state alone.
        rng = cp.random.RandomState(self.random_state)
        X = cp.asarray(X, dtype=cp.float32)
        n_samples, n_features = X.shape

        W = cp.maximum(rng.rand(n_samples, self.n_components, dtype=cp.float32), 1e-4)
        H = cp.maximum(rng.rand(self.n_components, n_features, dtype=cp.float32), 1e-4)

        for _ in range(self.max_iter):
            numerator_H = W.T @ X
            denominator_H = W.T @ W @ H + 1e-9
            H *= numerator_H / denominator_H
            H = cp.maximum(H, 1e-4)

            numerator_W = X @ H.T
            denominator_W = W @ H @ H.T + 1e-9
            W *= numerator_W / denominator_W
            W = cp.maximum(W, 1e-4)
        return W.get(), H.get()

    def _fit_transform_cpu(self, X):
        # A local generator leaves the caller's global NumPy random state alone.
        rng = np.random.RandomState(self.random_state)
        X = X.astype(np.float32)
        n_samples, n_features = X.shape

        W = np.maximum(rng.rand(n_samples, self.n_components).astype(np.float32), 1e-4)
        H = np.maximum(rng.rand(self.n_components, n_features).astype(np.float32), 1e-4)

        for _ in range(self.max_iter):
            numerator_H = W.T @ X
            denominator_H = W.T @ W @ H + 1e-9
            H *= numerator_H / denominator_H
            H = np.maximum(H, 1e-4)

            numerator_W = X @ H.T
            denominator_W = W @ H @ H.T + 1e-9
            W *= numerator_W / denominator_W
            W = np.maximum(W, 1e-4)
        return W, H

class BenchMake:
    FIXED_RANDOM_STATE = 42  # For any random operations in NMF, etc.
    DATA_TYPES = ('tabular', 'image', 'sequential', 'signal', 'graph')

    def __init__(self, n_jobs=-1):
        """
        Initialize BenchMake with the specified number of parallel jobs.

        n_jobs follows the joblib convention: None means 1 and -1 means all
        processors.
        """
        self.n_jobs = self._check_n_jobs(n_jobs)

    def _determine_batch_size(self, n_samples):
        """
        Automatically determine a batch size based on the number of samples and the number of jobs.
        Aim for roughly 10 batches per worker; clamp the result between 100 and 1000.
        """
        p = self.n_jobs if self.n_jobs > 0 else (os.cpu_count() or 1)
        batch_size = math.ceil(n_samples / (10 * p))
        batch_size = max(100, min(batch_size, 1000))
        return batch_size

    def partition(self, X, y, test_size=0.2, data_type='tabular', return_indices=False):
        """
        Partition the dataset into training and testing sets via archetypal analysis
        (with stable hashing) using FP32 throughout.

        The only inputs required from the user are:
            X, y, test_size, data_type, and return_indices.
        Batch size is automatically determined.

        Before GPU computations, the code estimates the required memory and checks
        available GPU memory. If insufficient, it issues a RuntimeWarning and uses
        the CPU for this call.

        If return_indices is False (default):
            returns (X_train, X_test, y_train, y_test), aligned with each other and
            in the internal hash order. The README lists the container returned
            for each data type.
        If return_indices is True:
            returns (train_indices, test_indices) as sorted lists of integer
            positions in X.
        """
        X = self._validate_inputs(X, y, test_size, data_type)
        if data_type == 'tabular':
            return self._partition_tabular(X, y, test_size, return_indices)
        elif data_type == 'image':
            return self._partition_image(X, y, test_size, return_indices)
        elif data_type == 'sequential':
            return self._partition_sequential(X, y, test_size, return_indices)
        elif data_type == 'signal':
            return self._partition_signal(X, y, test_size, return_indices)
        return self._partition_graph(X, y, test_size, return_indices)

    # --- Input validation ---

    def _validate_inputs(self, X, y, test_size, data_type):
        """
        Check the arguments of partition and return X ready for its data type.

        The checks run in a fixed order: data type, lengths, test_size, then
        numeric conversion. Valid inputs pass through with their values
        unchanged, so validation cannot affect which rows are selected.
        """
        self.n_jobs = self._check_n_jobs(self.n_jobs)
        if not isinstance(data_type, str) or data_type not in self.DATA_TYPES:
            allowed = ", ".join(repr(t) for t in self.DATA_TYPES)
            raise ValueError(f"Unsupported data_type {data_type!r}. Allowed values: {allowed}.")
        self._check_lengths(X, y)
        self._check_test_size(test_size)
        if data_type == 'sequential':
            return self._as_string_list(X)
        return self._as_numeric_input(X, data_type)

    @staticmethod
    def _check_n_jobs(n_jobs):
        if n_jobs is None:
            return 1
        if isinstance(n_jobs, (bool, np.bool_)) or not isinstance(n_jobs, numbers.Integral):
            raise TypeError(f"n_jobs must be an integer or None, got {n_jobs!r}.")
        if n_jobs == 0:
            raise ValueError("n_jobs must not be 0. Use a positive count, -1 for all processors, or None for 1.")
        return int(n_jobs)

    @staticmethod
    def _check_lengths(X, y):
        if not isinstance(X, (pd.DataFrame, pd.Series, np.ndarray, list, tuple)):
            raise TypeError(
                "X must be a pandas DataFrame or Series, a NumPy array, or a list "
                f"(a tuple for sequential data), got {type(X).__name__}."
            )
        if isinstance(X, np.ndarray) and X.ndim == 0:
            raise ValueError("X must have at least one dimension, got a 0-dimensional array.")
        n_rows = len(X)
        if n_rows == 0:
            raise ValueError("X is empty: it must contain at least two rows.")
        if y is None:
            return
        if not isinstance(y, (pd.DataFrame, pd.Series, np.ndarray, list)):
            raise TypeError(
                "y must be a pandas Series or DataFrame, a NumPy array, a list or None, "
                f"got {type(y).__name__}."
            )
        if isinstance(y, np.ndarray) and y.ndim == 0:
            raise ValueError("y must have at least one dimension, got a 0-dimensional array.")
        if len(y) != n_rows:
            raise ValueError(f"X and y must have the same number of rows: X has {n_rows}, y has {len(y)}.")

    @staticmethod
    def _check_test_size(test_size):
        # The value is only inspected here. The row count is computed from it
        # as given, because its type affects the rounding (a float32 0.07 and
        # a float64 0.07 give different counts at n = 100).
        is_scalar_array = (
            isinstance(test_size, np.ndarray)
            and test_size.ndim == 0
            and np.issubdtype(test_size.dtype, np.floating)
        )
        is_real = isinstance(test_size, (numbers.Real, decimal.Decimal)) or is_scalar_array
        if isinstance(test_size, (bool, np.bool_)) or not is_real:
            raise TypeError(f"test_size must be a real number between 0 and 1, got {test_size!r}.")
        try:
            in_range = bool(0 < test_size < 1)
        except ArithmeticError:  # a Decimal NaN cannot be compared
            in_range = False
        if not in_range:
            raise ValueError(f"test_size must satisfy 0 < test_size < 1, got {test_size!r}.")

    @staticmethod
    def _as_string_list(X):
        if isinstance(X, pd.DataFrame) or (isinstance(X, np.ndarray) and X.ndim != 1):
            raise ValueError("Sequential X must be a 1-D list, tuple, Series or array of strings.")
        if isinstance(X, (pd.Series, np.ndarray)):
            X = X.tolist()
        elif isinstance(X, tuple):
            X = list(X)
        for i, entry in enumerate(X):
            if not isinstance(entry, (str, bytes)):
                raise TypeError(
                    f"Sequential X must contain only strings: entry {i} is {type(entry).__name__}."
                )
        return X

    def _as_numeric_input(self, X, data_type):
        if isinstance(X, tuple):
            raise TypeError("X may be a tuple only for sequential data. Use a list or an array.")
        if isinstance(X, pd.Series):
            X = X.to_numpy()
        if isinstance(X, pd.DataFrame):
            values = X.values
        elif isinstance(X, np.ndarray):
            values = X
        else:
            try:
                values = np.asarray(X)
            except ValueError as exc:
                raise ValueError("X must be rectangular: its rows have different lengths.") from exc
        if values.ndim == 0 or 0 in values.shape[1:]:
            raise ValueError(f"X must contain at least one feature, got shape {values.shape}.")
        self._check_finite(self._to_float32(X, values))
        if data_type in ('image', 'graph') and values.ndim < 2:
            raise ValueError(f"{data_type} X must have at least 2 dimensions, got shape {values.shape}.")
        if data_type == 'tabular' and values.ndim > 2:
            raise ValueError(
                f"tabular X must be 1-D or 2-D, got shape {values.shape}. "
                "Use data_type 'image', 'signal' or 'graph' for higher dimensions."
            )
        if isinstance(X, pd.DataFrame):
            return X
        if data_type == 'tabular' and values.ndim == 1:
            return values.reshape(-1, 1)  # one feature, as the signal path does
        if isinstance(X, list) and (data_type in ('image', 'graph') or values.ndim != 2):
            return values
        return X

    @staticmethod
    def _to_float32(X, values):
        """Convert to float32 as the partition paths do, with a clear error on failure."""
        try:
            with np.errstate(over='ignore', invalid='ignore'):
                return values.astype(np.float32, copy=False)
        except (TypeError, ValueError) as exc:
            where = ""
            if isinstance(X, pd.DataFrame):
                bad = []
                for j, name in enumerate(X.columns):
                    try:
                        X.iloc[:, j].to_numpy().astype(np.float32)
                    except (TypeError, ValueError):
                        bad.append(name)
                where = f" in column(s) {bad[:5]}" + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
            raise ValueError(
                f"X contains non-numeric values{where}. Encode them as numbers first "
                "(for example with one-hot or ordinal encoding)."
            ) from exc

    @staticmethod
    def _check_finite(values):
        """Raise if any float32 value is NaN or infinite."""
        finite = np.isfinite(values)
        if finite.all():
            return
        count = int(finite.size - np.count_nonzero(finite))
        first = tuple(int(i) for i in np.unravel_index(np.argmin(finite), finite.shape))
        raise ValueError(
            f"X contains {count} non-finite value(s) (NaN or infinity, after conversion "
            f"to float32). The first is at index {first}. Impute or remove them first."
        )

    # --- Partitioning methods for each data type ---

    def _partition_tabular(self, X, y, test_size, return_indices):
        if isinstance(X, pd.DataFrame):
            X = X.values.astype(np.float32)
        X_ordered, y_ordered, order = self._order_data_by_hash(X, y)
        use_gpu = self._choose_device(X_ordered, test_size)
        batch_size = self._determine_batch_size(len(X_ordered))
        num_samples = len(X_ordered)
        num_archetypes = max(1, int(np.ceil(num_samples * test_size)))
        _, selected_indices = self._perform_archetypal_analysis(X_ordered, test_size, num_archetypes, batch_size, use_gpu)
        return self._split_data(X_ordered, y_ordered, selected_indices, return_indices, order)

    def _partition_image(self, X, y, test_size, return_indices):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if X.ndim >= 3:
            n_samples = X.shape[0]
            X = X.reshape(n_samples, -1).astype(np.float32)
        elif X.ndim == 2:
            X = X.astype(np.float32)
        else:
            raise ValueError("Unsupported image data shape.")
        X_ordered, y_ordered, order = self._order_data_by_hash(X, y)
        use_gpu = self._choose_device(X_ordered, test_size)
        batch_size = self._determine_batch_size(len(X_ordered))
        num_samples = len(X_ordered)
        num_archetypes = max(1, int(np.ceil(num_samples * test_size)))
        _, selected_indices = self._perform_archetypal_analysis(X_ordered, test_size, num_archetypes, batch_size, use_gpu)
        return self._split_data(X_ordered, y_ordered, selected_indices, return_indices, order)

    def _partition_signal(self, X, y, test_size, return_indices):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(-1, 1).astype(np.float32)
            elif X.ndim > 2:
                n_samples = X.shape[0]
                X = X.reshape(n_samples, -1).astype(np.float32)
            else:
                X = X.astype(np.float32)
        X_ordered, y_ordered, order = self._order_data_by_hash(X, y)
        use_gpu = self._choose_device(X_ordered, test_size)
        batch_size = self._determine_batch_size(len(X_ordered))
        num_samples = len(X_ordered)
        num_archetypes = max(1, int(np.ceil(num_samples * test_size)))
        _, selected_indices = self._perform_archetypal_analysis(X_ordered, test_size, num_archetypes, batch_size, use_gpu)
        return self._split_data(X_ordered, y_ordered, selected_indices, return_indices, order)

    def _partition_sequential(self, X, y, test_size, return_indices):
        if isinstance(X, pd.Series):
            X_seq = X.tolist()
        elif isinstance(X, list):
            X_seq = X
        else:
            raise ValueError("Sequential data must be a list or Series.")
        vectorizer = CountVectorizer(analyzer='char', lowercase=False)
        X_numerical = vectorizer.fit_transform(X_seq).toarray().astype(np.float32)
        X_ordered_num, y_ordered, order = self._order_data_by_hash(X_numerical, y)
        use_gpu = self._choose_device(X_ordered_num, test_size)
        batch_size = self._determine_batch_size(len(X_ordered_num))
        num_samples = len(X_ordered_num)
        num_archetypes = max(1, int(np.ceil(num_samples * test_size)))
        _, selected_indices = self._perform_archetypal_analysis(X_ordered_num, test_size, num_archetypes, batch_size, use_gpu)
        # Reorder the strings by the order already used for their numeric
        # encoding and for y. Hashing the strings separately gave a
        # different order and misaligned X and y (fixed in 1.1.3).
        X_seq_ordered = self._reindex_data(X_seq, order)
        return self._split_data(X_seq_ordered, y_ordered, selected_indices, return_indices, order)

    def _partition_graph(self, X, y, test_size, return_indices):
        if isinstance(X, pd.DataFrame):
            X = X.values
        if X.ndim > 2:
            n_samples = X.shape[0]
            X = X.reshape(n_samples, -1)
        X = X.astype(np.float32)
        X_ordered, y_ordered, order = self._order_data_by_hash(X, y)
        use_gpu = self._choose_device(X_ordered, test_size)
        batch_size = self._determine_batch_size(len(X_ordered))
        num_samples = len(X_ordered)
        num_archetypes = max(1, int(np.ceil(num_samples * test_size)))
        _, selected_indices = self._perform_archetypal_analysis(X_ordered, test_size, num_archetypes, batch_size, use_gpu)
        return self._split_data(X_ordered, y_ordered, selected_indices, return_indices, order)

    # --- Archetypal Analysis and Distance Computations (FP32) ---

    def _perform_archetypal_analysis(self, X, test_size, num_archetypes, batch_size=1000, use_gpu=None):
        if use_gpu is None:
            use_gpu = _gpu_usable()
        if isinstance(X, pd.DataFrame):
            X = X.values
        elif isinstance(X, list):
            X = np.array(X, dtype=np.float32)
        X = X.astype(np.float32)
        X_min = np.min(X, axis=0).astype(np.float32)
        X_max = np.max(X, axis=0).astype(np.float32)
        X_scaled = (X - X_min) / (X_max - X_min + 1e-9)
        X_scaled = X_scaled.astype(np.float32)
        n_samples, n_features = X_scaled.shape
        test_size_count = max(1, int(np.ceil(n_samples * test_size)))
        num_archetypes = test_size_count
        nmf = NMF(n_components=num_archetypes, max_iter=_NMF_ITERATIONS, random_state=42)
        W, H = nmf.fit_transform(X_scaled, use_gpu=use_gpu)
        explained_variances = np.var(W, axis=0)
        sorted_indices = np.argsort(explained_variances)[::-1]
        H_sorted = H[sorted_indices]
        distances = self._compute_distances(X_scaled, H_sorted, batch_size, use_gpu)
        taken = np.zeros(n_samples, dtype=bool)
        for i in range(num_archetypes):
            archetype_distances = distances[:, i].copy()
            archetype_distances[taken] = np.inf
            taken[np.argmin(archetype_distances)] = True
        return X_scaled, np.flatnonzero(taken).tolist()

    def _compute_distances(self, X_scaled, H_sorted, batch_size=1000, use_gpu=None):
        if use_gpu is None:
            use_gpu = _gpu_usable()
        if use_gpu:
            return self._compute_distances_gpu_batched(X_scaled, H_sorted, batch_size)
        else:
            return self._compute_distances_cpu_batched(X_scaled, H_sorted, batch_size)

    def _compute_distances_gpu_batched(self, X_scaled, H_sorted, batch_size=1000):
        n_samples = X_scaled.shape[0]
        n_archetypes = H_sorted.shape[0]
        distances = np.empty((n_samples, n_archetypes), dtype=np.float32)
        try:
            H_sorted_cp = cp.asarray(H_sorted, dtype=cp.float32)
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                X_batch = cp.asarray(X_scaled[start_idx:end_idx], dtype=cp.float32)
                batch_distances = cp.linalg.norm(
                    X_batch[:, cp.newaxis, :] - H_sorted_cp[cp.newaxis, :, :],
                    axis=2
                ).get()
                distances[start_idx:end_idx] = batch_distances
                del X_batch, batch_distances
                cp.get_default_memory_pool().free_all_blocks()
            del H_sorted_cp
            cp.get_default_memory_pool().free_all_blocks()
        except cp.cuda.memory.OutOfMemoryError:
            warnings.warn(
                "GPU out of memory computing distances. Falling back to the CPU for this step.",
                RuntimeWarning, stacklevel=2,
            )
            cp.get_default_memory_pool().free_all_blocks()
            return self._compute_distances_cpu_batched(X_scaled, H_sorted, batch_size)
        return distances

    def _compute_distances_cpu_batched(self, X_scaled, H_sorted, batch_size=500):
        n_samples = X_scaled.shape[0]
        n_archetypes, n_features = H_sorted.shape
        distances = np.empty((n_samples, n_archetypes), dtype=np.float32)
        # Work in blocks of rows and archetypes to keep the temporaries under
        # the cap. Each element uses the same formula whatever the block size.
        bytes_per_pair = max(1, n_features) * np.float32().itemsize * _DISTANCE_TEMP_COPIES
        max_pairs = max(1, _MAX_DISTANCE_TEMP_BYTES // bytes_per_pair)
        batch_size = max(1, min(batch_size, max_pairs))
        archetype_block = max(1, max_pairs // batch_size)
        def compute_batch(start_idx, end_idx):
            X_batch = X_scaled[start_idx:end_idx]
            batch_distances = np.empty((end_idx - start_idx, n_archetypes), dtype=np.float32)
            for first in range(0, n_archetypes, archetype_block):
                last = min(first + archetype_block, n_archetypes)
                batch_distances[:, first:last] = np.linalg.norm(
                    X_batch[:, np.newaxis, :] - H_sorted[np.newaxis, first:last, :],
                    axis=2
                )
            return (start_idx, end_idx, batch_distances)
        batches = [(i, min(i + batch_size, n_samples)) for i in range(0, n_samples, batch_size)]
        results = Parallel(n_jobs=self.n_jobs)(delayed(compute_batch)(start, end) for start, end in batches)
        for start, end, batch_distances in results:
            distances[start:end] = batch_distances
        return distances

    # --- GPU Memory Estimation and Check ---

    def _estimate_memory(self, X, test_size):
        n_samples, n_features = np.shape(X)  # X may be a list of rows
        n_components = max(1, int(np.ceil(n_samples * test_size)))
        size_X = n_samples * n_features * 4
        size_W = n_samples * n_components * 4
        size_H = n_components * n_features * 4
        size_X_scaled = size_X
        size_distance = n_samples * n_components * 4
        total = size_X + size_W + size_H + size_X_scaled + size_distance
        safety_factor = 1.5
        return total * safety_factor

    def _check_gpu_memory(self, X, test_size):
        """Return True if X is estimated to fit in free GPU memory. Changes no state."""
        estimated = self._estimate_memory(X, test_size)
        free_mem = cp.cuda.runtime.memGetInfo()[0]
        if free_mem < estimated:
            warnings.warn(
                f"Estimated GPU memory required is {estimated} bytes, but only "
                f"{free_mem} bytes are free. Using the CPU for this call.",
                RuntimeWarning, stacklevel=2,
            )
            return False
        return True

    def _choose_device(self, X, test_size):
        """Decide the device for one call, so no call affects a later one."""
        return _gpu_usable() and self._check_gpu_memory(X, test_size)

    # --- Hash-based ordering ---

    def _order_data_by_hash(self, X, y):
        row_hashes = []
        num_rows = len(X)
        for i in range(num_rows):
            row_i = self._get_row(X, i)
            row_bytes = self._row_to_bytes(row_i)
            h = hashlib.md5(row_bytes, usedforsecurity=False).hexdigest()
            row_hashes.append(h)
        # A stable sort keeps ties (identical rows) in input order.
        sorted_indices = np.argsort(row_hashes, kind='stable')
        X_ordered = self._reindex_data(X, sorted_indices)
        y_ordered = None if y is None else self._reindex_data(y, sorted_indices)
        return X_ordered, y_ordered, sorted_indices

    def _get_row(self, X, i):
        if isinstance(X, pd.DataFrame):
            return X.iloc[i].values
        elif isinstance(X, pd.Series):
            return X.iloc[i]
        elif isinstance(X, np.ndarray):
            return X[i]
        elif isinstance(X, list):
            return X[i]
        else:
            raise TypeError("Unsupported type for X in _get_row().")

    def _row_to_bytes(self, row_i):
        if isinstance(row_i, str):
            return row_i.encode('utf-8')
        if isinstance(row_i, (np.ndarray, list, tuple)):
            try:
                arr = np.array(row_i, dtype=np.float32).reshape(-1)
                return arr.tobytes()
            except ValueError:
                return str(row_i).encode('utf-8')
        else:
            return str(row_i).encode('utf-8')

    def _reindex_data(self, data, indices):
        if isinstance(data, pd.DataFrame):
            return data.iloc[indices].reset_index(drop=True)
        elif isinstance(data, pd.Series):
            return data.iloc[indices].reset_index(drop=True)
        elif isinstance(data, np.ndarray):
            return data[indices]
        elif isinstance(data, list):
            return [data[i] for i in indices]
        else:
            raise TypeError("Unsupported data type in _reindex_data.")

    # --- Splitting train/test with optional return of indices ---

    def _split_data(self, X, y, selected_indices, return_indices, order=None):
        test_set = set(selected_indices)
        all_set = set(range(len(X)))
        train_set = sorted(all_set - test_set)
        test_set = sorted(test_set)
        if len(test_set) == 0:
            raise ValueError("No instances selected for the test set.")
        if len(train_set) == 0:
            raise ValueError("No instances left for the training set.")
        if return_indices:
            # Positions above index the hash-ordered data. Map them back to
            # the caller's row positions, so X[test_indices] is the test set.
            # Before 1.1.3 the hash-order positions were returned as they were.
            if order is not None:
                train_set = sorted(int(order[i]) for i in train_set)
                test_set = sorted(int(order[i]) for i in test_set)
            return train_set, test_set
        else:
            X_train = self._reindex_data(X, train_set)
            X_test = self._reindex_data(X, test_set)
            y_train = None if y is None else self._reindex_data(y, train_set)
            y_test = None if y is None else self._reindex_data(y, test_set)
            return X_train, X_test, y_train, y_test
