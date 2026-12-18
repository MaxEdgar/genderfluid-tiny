"""Logistic regression classifier with temperature probability calibration.

The module keeps sklearn/scipy imports inside ``train()`` so that loading a
model and running inference never imports sklearn or scipy. Inference only
needs the stored coefficients: ``softmax((X @ coef_.T + intercept_) / T)``,
all of which is plain numpy. T is fitted on held-out data (temperature
scaling). Old model files may still carry legacy per-class sigmoid (Platt)
calibration parameters, which are applied when present.
"""

import numpy as np
from typing import Optional


LABELS = ["girl-associated", "boy-associated", "uncertain"]
LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}
NUM_CLASSES = 3
MIN_EXAMPLES_PER_CLASS = 5


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class NameClassifier:
    """
    Logistic regression classifier for name-gender association.

    Probabilities are calibrated with temperature scaling fitted on held-out
    data (``fit_temperature``). Older model files may still carry legacy
    per-class sigmoid (Platt) calibration parameters; those are applied when
    non-identity so old models keep working.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        min_confidence: float = 0.70,
        temperature: float = 1.0,
    ):
        self.C = C
        self.max_iter = max_iter
        self.min_confidence = min_confidence
        self.temperature = float(temperature)
        # sklearn model, set only while training (kept for introspection/tests).
        # Inference never touches it; scores come from the numpy arrays below.
        self.model: Optional[object] = None
        # Numpy weights used for inference: coef_ shape (NUM_CLASSES, dims).
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.class_prior_: Optional[np.ndarray] = None
        # Per-class sigmoid calibration parameters: A, B for sigmoid(A*raw + B)
        self.calib_A: Optional[np.ndarray] = None
        self.calib_B: Optional[np.ndarray] = None
        # Optional bloom filter of n-grams seen in training (set by loaders or
        # trainers) so inference can detect out-of-vocabulary names.
        self.bloom = None

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        X_cal=None,
        y_cal=None,
    ) -> None:
        """Train the classifier with all 3 classes guaranteed.

        If held-out calibration data (``X_cal``, ``y_cal``) is given, a
        temperature is fitted on it with ``fit_temperature``.

        sklearn/scipy are imported here so they never load on the inference path.
        """
        from scipy import sparse
        from sklearn.linear_model import LogisticRegression

        rng = np.random.RandomState(42)
        unique_classes = set(y.tolist())
        missing = set(range(NUM_CLASSES)) - unique_classes

        X_train = X
        y_train = y.copy()
        sw_train = sample_weight.copy() if sample_weight is not None else None

        for cls in sorted(missing):
            n_pad = MIN_EXAMPLES_PER_CLASS
            y_pad = np.full(n_pad, cls, dtype=int)
            if sparse.issparse(X_train):
                # Keep the matrix sparse so large training sets stay in memory.
                X_pad = sparse.csr_matrix(
                    (rng.randn(n_pad, X.shape[1]) * 0.001).astype(np.float32)
                )
                X_train = sparse.vstack([X_train, X_pad])
            else:
                X_pad = rng.randn(n_pad, X.shape[1]).astype(np.float32) * 0.001
                X_train = np.vstack([X_train, X_pad])
            y_train = np.concatenate([y_train, y_pad])
            if sw_train is not None:
                w_pad = np.full(n_pad, 0.001)
                sw_train = np.concatenate([sw_train, w_pad])
            else:
                sw_train = np.concatenate([
                    np.ones(len(y), dtype=np.float32),
                    np.full(n_pad, 0.001, dtype=np.float32),
                ])

        self.model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=42,
        )
        self.model.fit(X_train, y_train, sample_weight=sw_train)

        # Copy weights to numpy for sklearn-free inference.
        self.coef_ = self.model.coef_.astype(np.float32)
        self.intercept_ = self.model.intercept_.astype(np.float32)
        self.classes_ = np.asarray(self.model.classes_)
        prior = getattr(self.model, "class_prior_", None)
        self.class_prior_ = None if prior is None else np.asarray(prior, dtype=np.float32)

        # Identity per-class calibration. Old models stored a Platt sigmoid
        # fitted on the training rows themselves, which made held-out
        # probabilities badly overconfident (51% of test names showed 100.0%).
        # New models use one temperature fitted on held-out data instead; the
        # binary format is unchanged (calib_A/B stay identity and T lives in
        # the classifier config JSON).
        self.calib_A = np.ones(NUM_CLASSES, dtype=np.float32)
        self.calib_B = np.zeros(NUM_CLASSES, dtype=np.float32)
        self.temperature = 1.0
        if X_cal is not None and y_cal is not None:
            self.fit_temperature(X_cal, y_cal)

        import gc
        gc.collect()

    def fit_temperature(self, X_cal, y_cal) -> float:
        """Fit one scalar temperature on held-out data by minimising NLL.

        Temperature scaling divides the raw decision scores before softmax:
        P = softmax(scores / T). T > 1 softens overconfident outputs and does
        not change the argmax class. Uses golden-section search on log T, so
        no scipy/sklearn import is needed.
        """
        y_cal = np.asarray(y_cal, dtype=int)
        if len(y_cal) < 20:
            return 1.0
        scores = self._decision_scores(X_cal).astype(np.float64)
        rows = np.arange(len(y_cal))

        def nll(log_t: float) -> float:
            z = scores / np.exp(log_t)
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            p = e / e.sum(axis=1, keepdims=True)
            return float(-np.mean(np.log(np.clip(p[rows, y_cal], 1e-12, None))))

        lo, hi = np.log(0.1), np.log(10.0)
        phi = (np.sqrt(5.0) - 1.0) / 2.0
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc, fd = nll(c), nll(d)
        for _ in range(48):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = nll(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = nll(d)
        self.temperature = float(np.exp((lo + hi) / 2.0))
        return self.temperature

    # ------------------------------------------------------------------
    # Inference (numpy only; no sklearn/scipy)
    # ------------------------------------------------------------------

    def _decision_scores(self, X):
        """Raw decision scores of shape (n_rows, NUM_CLASSES).

        Accepts a dense ndarray, a scipy CSR matrix (duck-typed via .indptr),
        or a numpy CSR tuple ``(data, cols, indptr, n_rows)`` produced by
        ``FeatureExtractor.extract_batch_arrays``.
        """
        if isinstance(X, tuple):
            data, cols, indptr, n_rows = X
            return self._sparse_scores(data, cols, indptr, n_rows)
        if hasattr(X, "indptr"):
            return self._sparse_scores(X.data, X.indices, X.indptr, X.shape[0])
        return (X @ self.coef_.T + self.intercept_).astype(np.float32)

    def _sparse_scores(self, data, cols, indptr, n_rows):
        """Sparse matrix multiply in pure numpy: X @ coef_.T + intercept_."""
        coefT = self.coef_.T  # (dims, NUM_CLASSES)
        nnz = len(data)
        if nnz == 0:
            return np.tile(self.intercept_, (n_rows, 1)).astype(np.float32)
        seg_lens = np.diff(indptr)
        row_idx = np.repeat(np.arange(n_rows), seg_lens)
        sub = coefT[cols] * data[:, None]  # (nnz, NUM_CLASSES)
        scores = np.zeros((n_rows, NUM_CLASSES), dtype=np.float32)
        np.add.at(scores, row_idx, sub)
        scores += self.intercept_
        return scores

    def _calibrate_proba(self, raw_proba: np.ndarray) -> np.ndarray:
        """Apply sigmoid calibration to raw probabilities."""
        if self.calib_A is None:
            return raw_proba
        # New models store identity calibration (probability calibration is
        # done by temperature scaling before softmax).
        if (np.all(self.calib_A == 1.0) and self.calib_B is not None
                and np.all(self.calib_B == 0.0)):
            return raw_proba

        calibrated = np.zeros_like(raw_proba)
        for c in range(raw_proba.shape[1]):
            raw = raw_proba[:, c].clip(1e-7, 1 - 1e-7)
            logit = np.log(raw / (1 - raw))
            calibrated[:, c] = _sigmoid(self.calib_A[c] * logit + self.calib_B[c])

        # Renormalize
        row_sums = calibrated.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-10)
        calibrated /= row_sums
        return calibrated

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get calibrated probabilities. Always returns shape (n, 3)."""
        if self.coef_ is None:
            raise RuntimeError("Model not trained. Call train() first.")

        scores = self._decision_scores(X)
        # Temperature scaling: T > 1 softens overconfident logits.
        if self.temperature != 1.0:
            scores = scores / np.float32(self.temperature)
        # Stable softmax (matches sklearn lbfgs multinomial to float precision).
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        raw_proba = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        raw_proba = raw_proba.astype(np.float32)

        return self._calibrate_proba(raw_proba)

    def predict(self, X: np.ndarray) -> tuple:
        """
        Predict class and probabilities.
        Returns (class_indices, probabilities) where probabilities shape is (n_samples, 3)
        """
        proba = self.predict_proba(X)

        max_proba = np.max(proba, axis=1)
        below_threshold = max_proba < self.min_confidence

        class_indices = np.argmax(proba, axis=1)
        class_indices[below_threshold] = LABEL_TO_IDX["uncertain"]

        return class_indices, proba

    def get_config(self) -> dict:
        return {
            "C": self.C,
            "max_iter": self.max_iter,
            "min_confidence": self.min_confidence,
            "temperature": self.temperature,
        }

    @classmethod
    def from_config(cls, config: dict) -> "NameClassifier":
        return cls(
            C=config.get("C", 1.0),
            max_iter=config.get("max_iter", 1000),
            min_confidence=config.get("min_confidence", 0.70),
            temperature=float(config.get("temperature", 1.0)),
        )
