"""Cached Campaign Auditor fitting for offline artifacts."""

from src.models.campaign_auditor import CampaignAuditorModel
from src.models.campaign_auditor_core import CampaignAuditorModel as _CoreModel


def _post_signature(posts):
    return tuple((
        p.get("video_id"), p.get("published_at"), p.get("view_count"),
        p.get("like_count"), p.get("duration"), p.get("title"),
        str(p.get("tags")), str(p.get("description")), p.get("category_id"),
    ) for p in posts)


class CachedRawCampaignAuditorModel(CampaignAuditorModel):
    """Reuse raw features for unchanged creators across draws."""

    def fit(self, train_draws):
        self._creator_raw_cache = {}
        return super().fit(train_draws)

    def _raw_features(self, posts_by_creator):
        if self.vectorizers_ is None:
            return _CoreModel._raw_features(self, posts_by_creator)
        cache = getattr(self, "_creator_raw_cache", None)
        if cache is None:
            cache = self._creator_raw_cache = {}
        raw = {}
        for raw_cid in sorted(posts_by_creator, key=str):
            cid = str(raw_cid)
            posts = posts_by_creator[raw_cid]
            key = (cid, _post_signature(posts))
            value = cache.get(key)
            if value is None:
                value = _CoreModel._raw_features(self, {raw_cid: posts}).get(cid, {})
                cache[key] = value
            raw[cid] = value
        hook_cache = getattr(self, "_fit_raw_cache", None)
        if hook_cache is not None:
            hook_cache.append(raw)
        return raw


def fit_auditor(draws):
    model = CachedRawCampaignAuditorModel(views_only=False).fit(draws)
    try:
        model.__class__ = CampaignAuditorModel
    except TypeError:
        pass
    model.__dict__.pop("_creator_raw_cache", None)
    model.__dict__.pop("_fit_raw_cache", None)
    return model
