"""Campaign Auditor (Agent 3): per-draw 3-head Noisy-OR anomaly detector."""

import math

import numpy as np
from src.models.compat import make_logistic_regression

from src.models.auditor_signals import (  # noqa: F401
    AUDITOR_FLAG_COUNT,
    DELETION_FEATURES,
    REASON_ORDER,
    SIGNAL_KEYS,
    SPIKE_FEATURES,
    TOPIC_SWAP_FEATURES,
    deletion_score,
    doc_text,
    fit_vectorizers,
    spike_score,
    topic_swap_score,
)

HEAD_KEYS = {
    "spike": SPIKE_FEATURES,
    "deletion": DELETION_FEATURES,
    "topic_swap": TOPIC_SWAP_FEATURES,
}
CANDIDATE_C = (0.25, 0.5, 1.0)


def _robust_z(values):
    arr = np.asarray(values, dtype=float)
    med = float(np.median(arr))
    scale = 1.4826 * float(np.median(np.abs(arr - med)))
    if scale < 1e-9:
        std = float(np.std(arr))
        scale = std if std > 1e-9 else 1.0
    return np.clip((arr - med) / scale, -8.0, 8.0)


def _sigmoid(logit):
    logit = max(-60.0, min(60.0, float(logit)))
    return 1.0 / (1.0 + math.exp(-logit))


class CampaignAuditorModel:
    def __init__(self, views_only=False, flag_count=AUDITOR_FLAG_COUNT, random_state=42, C=None):
        if isinstance(flag_count, bool) or not isinstance(flag_count, int) or flag_count < 1:
            raise ValueError("flag_count must be an integer >= 1")
        self.views_only = bool(views_only)
        self.flag_count = flag_count
        self.random_state = int(random_state)
        self.C = None if C is None else float(C)
        self.vectorizers_ = None
        self.heads_ = None
        self.head_C_ = None
        self.coef_ = None
        self.intercept_ = 0.0
        self.clean_risk_p90 = 0.55

    def _raw_features(self, posts_by_creator):
        raw = {}
        for raw_cid in sorted(posts_by_creator, key=str):
            cid = str(raw_cid)
            posts = posts_by_creator[raw_cid]
            raw[cid] = {
                "spike": spike_score(posts, views_only=self.views_only),
                "deletion": deletion_score(posts),
                "topic_swap": topic_swap_score(posts, vectorizer=self.vectorizers_),
            }
        return raw

    @staticmethod
    def _draw_matrices(raw):
        creators = sorted(raw)
        matrices = {}
        for head, keys in HEAD_KEYS.items():
            arr = np.asarray(
                [[float(raw[cid][head][key]) for key in keys] for cid in creators],
                dtype=float,
            )
            z = np.empty_like(arr)
            for j in range(len(keys)):
                z[:, j] = _robust_z(arr[:, j])
            matrices[head] = {cid: z[pos] for pos, cid in enumerate(creators)}
        return creators, matrices

    def _fit_logistic(self, X, y, C):
        X_arr, y_arr = np.asarray(X, dtype=float), np.asarray(y, dtype=int)
        if len(set(y_arr.tolist())) < 2:
            raise ValueError("train draws need both classes")
        model = make_logistic_regression(
            C, max_iter=500, class_weight="balanced",
            random_state=self.random_state,
        ).fit(X_arr, y_arr)
        return model.coef_[0].astype(float), float(model.intercept_[0])

    def _fit_head(self, X, y, name):
        C = 1.0 if not self.head_C_ else float(self.head_C_.get(name, 1.0))
        return self._fit_logistic(X, y, C)

    def fit(self, train_draws):
        if not train_draws:
            raise ValueError("train_draws must be a non-empty sequence")
        docs = []
        for draw in train_draws:
            for cid in sorted(draw["posts_by_creator"]):
                docs.extend(doc_text(p) for p in draw["posts_by_creator"][cid])
        docs = [doc for doc in docs if doc.strip()]
        if not docs:
            raise ValueError("train_draws have no usable text documents")
        stride = max(1, len(docs) // 3000)
        self.vectorizers_ = fit_vectorizers(docs[::stride][:3000])

        per_draw = []
        for draw in train_draws:
            raw = self._raw_features(draw["posts_by_creator"])
            if not raw:
                continue
            creators, matrices = self._draw_matrices(raw)
            types = {
                str(cid): (details or {}).get("type")
                for cid, details in draw.get("alterations", {}).items()
            }
          æX§zÍ{ß]œ…ªìrëS…ëh¢V¥­æÊ¶§NŠÞiÛazjÞiÛh¢Z.¶›­‰ÚÛW@#´)´Ñøž•Û-v‹­¡÷ìzÞ¸Û        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/", include_in_schema=False)
    def index():
        path = WEB_DIR / "index.html"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Web UI not found")
        return FileResponse(path)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    return app


app = create_app()
