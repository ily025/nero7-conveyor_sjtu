"""Assess absolute reference evidence for display. No motion interfaces."""

from dataclasses import dataclass, field
from math import isfinite


def _threshold(value):
    if type(value) not in (int, float) or not isfinite(value) or not -1. <= value <= 1.:
        raise ValueError('未知检测阈值必须是 [-1, 1] 内的原始匹配分')
    return float(value)


@dataclass(frozen=True)
class Calibration:
    model_version: str | None = None
    reference_revision: str | None = None
    default: float | None = None
    per_class: dict = field(default_factory=dict)

    @classmethod
    def from_config(cls, data):
        if data is None:
            return cls()
        if not isinstance(data, dict) or set(data) - {'model_version','reference_revision','default_threshold','class_thresholds'}:
            raise ValueError('未知检测配置无效')
        version, revision = data.get('model_version'), data.get('reference_revision')
        overrides = data.get('class_thresholds', {})
        if (not isinstance(version, str) or not version or not isinstance(revision,str) or not revision
                or not isinstance(overrides,dict)
                or any(not isinstance(k,str) or not k for k in overrides)):
            raise ValueError('未知检测阈值必须关联模型版本、参考库版本和有效类别')
        default = data.get('default_threshold')
        return cls(version, revision, None if default is None else _threshold(default),
                   {k:_threshold(v) for k,v in overrides.items()})


def raw_ranking(evidence, names):
    """The best matching exemplar supplies all metrics for that class."""
    return sorted((dict(class_id=label, name=names.get(label,label), **metrics)
                   for label,metrics in evidence.items()), key=lambda row:(-row['raw_match'],row['class_id']))


def assess(top, wrist_views, calibration, *, model_version, reference_revision):
    cameras = {'top': top, 'wrist': [rows for rows in wrist_views if rows]}
    ranked = [('top',None,top)] if top else []
    ranked.extend(('wrist',i,rows) for i,rows in enumerate(wrist_views,1) if rows)
    if not ranked:
        return dict(state='uncertain', reason='no_reference_match', best=None, threshold=None)
    camera,index,rows = max(ranked,key=lambda item:item[2][0]['raw_match'])
    best = dict(rows[0], camera=camera, view_index=index,
                margin=rows[0]['raw_match']-rows[1]['raw_match'] if len(rows)>1 else None)
    same_version = (calibration.model_version == model_version
                    and calibration.reference_revision == reference_revision)
    threshold = calibration.per_class.get(best['class_id'],calibration.default) if same_version else None
    if threshold is None:
        state,reason = 'uncalibrated','threshold_not_calibrated_for_catalog'
    elif best['raw_match'] < threshold:
        state,reason = 'suspected_unknown','absolute_reference_match_below_threshold'
    else:
        state,reason = 'known','absolute_reference_match_at_least_threshold'
    return dict(state=state, reason=reason, best=best, threshold=threshold,
                available_cameras=[key for key,values in cameras.items() if values])
