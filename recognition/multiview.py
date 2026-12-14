"""Frozen DINOv3 descriptors and class scoring for RGB and measured geometry."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PREPROCESSING = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
from wrist_selection import associate_wrist, crop_wrist


SIZES = (448, 560, 672, 896, 1120)


@dataclass(frozen=True)
class View:
    rgb: np.ndarray
    mask: np.ndarray | None = None
    geometry: dict | None = None
    stamp: float | None = None
    visibility: float | None = None


@dataclass(frozen=True)
class Features:
    cls: np.ndarray
    pooled: np.ndarray
    patches: np.ndarray
    coordinates: np.ndarray
    geometry: dict | None
    head: dict[str, float]
    input_px: int
    elapsed_ms: float


@dataclass(frozen=True)
class Reference:
    class_id: str
    name: str
    features: Features


def belt_foreground(rgb):
    """A soft cue for grey parts on the green belt, with an unmasked fallback."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    green = cv2.inRange(hsv, (28, 42, 18), (99, 255, 255)) != 0
    dark = hsv[..., 2] < 30
    if green.mean() < .12:
        return None
    foreground = np.uint8(~(green | dark))
    kernel = np.ones((3, 3), np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(foreground)
    if count <= 1:
        return None
    height, width = foreground.shape
    offset = (centers[1:] / [width, height] - [.5, .55])
    size = stats[1:, cv2.CC_STAT_AREA]
    scores = np.sqrt(size) / (1.+6.*np.sum(offset**2, axis=1))
    return labels == (1 + int(scores.argmax()))


def wrist_view(rgb, stamp):
    mask = belt_foreground(rgb)
    if mask is None or not mask.any():
        return View(rgb, stamp=stamp)
    ys, xs = np.nonzero(mask)
    pad = max(5, round(.14 * max(np.ptp(xs), np.ptp(ys))))
    y0, x0 = max(0, int(ys.min())-pad), max(0, int(xs.min())-pad)
    y1, x1 = min(len(rgb), int(ys.max())+pad+1), min(rgb.shape[1], int(xs.max())+pad+1)
    return View(rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1], stamp=stamp)


@dataclass(frozen=True)
class Region:
    view: View
    center: np.ndarray
    scale: float
    shape_score: float
    color: np.ndarray


def wrist_regions(bgr, stamp, roi):
    height, width = bgr.shape[:2]
    x0,y0,x1,y1 = (round(p*s) for p,s in zip(roi,(width,height)*2))
    rgb = cv2.cvtColor(bgr[y0:y1,x0:x1], cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    green = cv2.inRange(hsv,(28,33,18),(99,255,255)) != 0
    glare = (hsv[..., 1] < 65) & (hsv[..., 2] >= 238)
    fg = np.uint8(~green & ~glare & (hsv[...,2] >= 38))
    kernel = np.ones((5,5),np.uint8)
    fg = cv2.morphologyEx(cv2.morphologyEx(fg,cv2.MORPH_OPEN,kernel),cv2.MORPH_CLOSE,kernel)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(fg)
    height, width = fg.shape
    results = []
    indexes = np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:12]+1
    for label in indexes:
        x,y,w,h,area = stats[label]
        if area < max(40, height*width*.00055) or min(w,h) < 6:
            continue
        # Always crop original RGB; the component map cannot erase holes or
        # pale edge details. Long strips and clipped components score lower.
        edge_count = sum((x == 0, y == 0, x+w == width, y+h == height))
        compactness = (min(w,h)/max(w,h))**.55 * np.sqrt(area/(w*h))
        shape = compactness / (1.+1.4*edge_count)
        pad = max(7, round(.17*max(w,h)))
        xs = slice(max(0, x-pad), min(width, x+w+pad))
        ys = slice(max(0, y-pad), min(height,y+h+pad))
        center = centers[label] / [width,height]
        mask = labels[ys,xs]==label
        view = View(rgb[ys,xs].copy(), mask, stamp=stamp)
        color = np.median(lab[ys,xs][mask][::8],axis=0)
        results.append(Region(view,center,float(np.sqrt(area/(height*width))),float(shape),color))
    return results


def legacy_track_wrist_segment(frames, roi):
    """Original association retained for comparisons with archived attempts."""
    tracked = []
    next_region = previous_region = anchor = None
    for stamp, bgr in sorted(frames.items(), reverse=True):
        regions = wrist_regions(bgr,stamp,roi)
        if not regions:
            continue
        def color_error(region):
            return np.linalg.norm((region.color-anchor.color)/[58.,9.,9.])

        def evidence(region):
            score = region.shape_score * math.sqrt(region.scale)
            if next_region is None:
                offset = np.linalg.norm(region.center-np.array([.43,.53]))
                return score / (1.+7*offset**2)
            elapsed = next_region.view.stamp-stamp
            center = next_region.center
            if previous_region is not None:
                interval = previous_region.view.stamp-next_region.view.stamp
                shift = (next_region.center-previous_region.center)*elapsed/max(.01,interval)
                center = center + np.clip(shift,-.20,.20)
            offset = np.linalg.norm(region.center-center)
            scale_gap = abs(math.log(region.scale/next_region.scale))
            color_gap = color_error(region)
            return score*np.exp(-1.6*offset/(.14+elapsed)-.32*scale_gap-1.4*color_gap**2)
        region = max(regions,key=evidence)
        if next_region is not None:
            elapsed = next_region.view.stamp-stamp
            offset = np.linalg.norm(region.center-next_region.center)
            # An abrupt component change well outside both footprints is not
            # evidence of the tracked object. Mild clipping and blur still vote.
            if offset > .12+2.15*elapsed+.4*(region.scale+next_region.scale):
                continue
            if color_error(region)>1.4:
                continue
        else:
            anchor = region
        tracked.append(region.view)
        previous_region, next_region = next_region, region
    return tracked[::-1]


def track_wrist_segment(frames, roi):
    """Return native crops only from a visible, temporally associated object."""
    views = []
    for candidate in associate_wrist(frames, roi):
        rgb, mask = crop_wrist(frames[candidate.stamp],candidate)
        visibility = candidate.evidence * min(1., candidate.margin/.20)
        views.append(View(rgb,mask,stamp=candidate.stamp,visibility=visibility))
    return views


def frame_quality(view):
    rgb = view.rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = view.mask if view.mask is not None else np.ones(gray.shape, bool)
    area = float(mask.sum()) if view.mask is not None else .25*mask.size
    edge_contact = sum(np.count_nonzero(edge) for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    sharpness = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)[mask])) if mask.any() else 0.
    intact = 1. - edge_contact / (2*sum(gray.shape))
    exposure = float(np.mean((gray[mask]>32) & (gray[mask]<246))) if mask.any() else 0.
    return sharpness, area, intact, exposure


def select_views(views, limit=5, *, prefer_recent=False, statistics=None):
    if not views:
        return []
    if statistics is None:
        statistics = np.asarray([frame_quality(view) for view in views])
    low, high = np.percentile(statistics, [10, 90], axis=0)
    rank = np.clip((statistics-low)/np.maximum(high-low, 1e-9), 0, 1)
    quality = .25 + rank @ [.32, .30, .23, .15]  # every usable view can contribute
    measured_visibility = any(view.visibility is not None for view in views)
    visibility = np.asarray([1. if view.visibility is None else view.visibility for view in views])
    if measured_visibility:
        quality = quality * (.4+.6*visibility)
    diversity_weight = .18 if measured_visibility else .45
    stamps = np.array([v.stamp if v.stamp is not None else i for i, v in enumerate(views)])
    if prefer_recent:
        recency = np.clip((stamps-stamps.max()+.35)/.35,0.,1.)
        quality *= .78+.22*recency
    picks = []
    for _ in range(min(limit, len(views))):
        diversity = (0. if not picks else
                     np.min(abs(stamps[:, None]-stamps[picks]), axis=1) / max(1.e-6, np.ptp(stamps)))
        scores = quality + diversity_weight*diversity*visibility
        scores[picks] = -np.inf
        picks.append(int(np.argmax(scores)))
    return [(views[i], float(quality[i])) for i in picks]


def image_input(view, max_size, patch):
    """Use the native ROI up to the requested size, then pad to a patch boundary."""
    h, w = view.rgb.shape[:2]
    scale = min(1., max_size/max(h, w))
    shape = (max(1, round(w*scale)), max(1, round(h*scale)))
    rgb = cv2.resize(view.rgb, shape, interpolation=cv2.INTER_AREA) if scale < 1. else view.rgb
    side = max(patch*2, math.ceil(max(rgb.shape[:2])/patch)*patch)
    mask = view.mask if view.mask is not None else np.ones((h, w), bool)
    mask = cv2.resize(mask.astype(np.float32), shape, interpolation=cv2.INTER_AREA)
    image = np.full((side, side, 3), 128, np.uint8)
    foreground = np.zeros((side, side), np.float32)
    y, x = (side-rgb.shape[0])//2, (side-rgb.shape[1])//2
    image[y:y+shape[1], x:x+shape[0]] = rgb
    foreground[y:y+shape[1], x:x+shape[0]] = mask
    array = image.astype(np.float32) / 255.
    array = (array-np.asarray(PREPROCESSING['mean'], dtype=np.float32)) / np.asarray(
        PREPROCESSING['std'], dtype=np.float32)
    occupancies = foreground.reshape(side//patch, patch, side//patch, patch).mean((1, 3))
    return torch.from_numpy(array.transpose(2, 0, 1).copy())[None], occupancies, side


class Encoder:
    def __init__(self, backbone, device, *, head=None, classes=()):
        self.device = torch.device(device)
        self.backbone = backbone.eval().requires_grad_(False)
        self.head, self.classes = head, tuple(c['id'] for c in classes)

    @contextmanager
    def time_frame_forward(self):
        """Time just the shared DINOv3 backbone, including the portable predictor path."""
        timing = {}
        if self.device.type == 'cuda':
            stream = torch.cuda.current_stream(self.device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            def begin(module, inputs):
                start.record(stream)

            def finish(module, inputs, output):
                end.record(stream)
                timing['recorded'] = True
        else:
            def begin(module, inputs):
                timing['start'] = time.perf_counter()

            def finish(module, inputs, output):
                timing['ms'] = (time.perf_counter() - timing['start']) * 1000

        with self.backbone.register_forward_pre_hook(begin), self.backbone.register_forward_hook(finish):
            yield timing
        if timing.get('recorded'):
            end.synchronize()
            timing['ms'] = start.elapsed_time(end)

    @torch.inference_mode()
    def encode(self, view, size=672):
        begin = time.perf_counter()
        patch = self.backbone.config.patch_size
        image, proportions, side = image_input(view, size, patch)
        weights = proportions.ravel()
        active = np.flatnonzero(weights > 0.)
        selected = active[np.linspace(0, len(active)-1, min(80, len(active)), dtype=int)]
        if not len(selected):
            return self.encode(View(view.rgb, geometry=view.geometry), size)
        yy, xx = np.unravel_index(selected, proportions.shape)
        xy = np.stack((xx, yy), axis=-1).astype(np.float32)
        xy = (xy-xy.min(0)) / np.maximum(1., np.ptp(xy, axis=0))
        precision = (torch.autocast('cuda', dtype=torch.bfloat16)
                     if self.device.type == 'cuda' and torch.cuda.is_bf16_supported() else nullcontext())
        with precision:
            output = self.backbone(pixel_values=image.to(self.device))
            cls = output.pooler_output.float()
            tokens = output.last_hidden_state[0, 1+self.backbone.config.num_register_tokens:].float()
            weighted = (tokens*torch.as_tensor(weights, device=self.device)[:, None]).sum(0)
            local = F.normalize(tokens.index_select(0, torch.as_tensor(selected, device=self.device)), dim=-1)
            logits = {} if self.head is None else dict(zip(self.classes, self.head(cls)[0].float().softmax(0).tolist()))
        global_vector = F.normalize(cls, dim=-1)[0].cpu().numpy()
        pooled = F.normalize(weighted, dim=0).cpu().numpy()
        return Features(global_vector, pooled, local.cpu().numpy().astype(np.float16), xy,
                        view.geometry, logits, side, (time.perf_counter()-begin)*1000)


def geometry_score(query, reference):
    if not query or not reference:
        return None
    a, b = (np.array(item['dimensions_m'], dtype=float) for item in (query, reference))
    if not np.isfinite([a, b]).all() or min(a.min(), b.min()) <= 0.:
        return None
    ratio = np.mean(np.abs(np.log(a/b)))
    a, b = (item.get('height_profile') for item in (query, reference))
    shape = .0 if a is None or b is None else .35*np.mean(np.abs(np.asarray(a)-b))
    return float(2*np.exp(-(ratio+shape)/.30)-1)


def _local_scores(query, ref):
    matrix = query.patches.astype(np.float32) @ ref.patches.astype(np.float32).T
    best = matrix.argmax(axis=1)
    mutual = matrix.argmax(axis=0)[best] == np.arange(len(best))
    i = np.flatnonzero(mutual)
    j = best[i]
    coverage = len(i)/(min(matrix.shape))
    a, b = query.coordinates[i], ref.coordinates[j]
    distances_a = np.linalg.norm(a[:, None]-a[None, :], axis=2)
    distances_b = np.linalg.norm(b[:, None]-b[None, :], axis=2)
    consistency = 1.-min(1., 2*float(np.median(np.abs(distances_a-distances_b)))) if len(i)>1 else .0
    similarity = float(np.mean(matrix[i, j])) if len(i) else .0
    return similarity, consistency, coverage


def local_match(query, ref):
    similarity, consistency, coverage = _local_scores(query, ref)
    return similarity*(.60+.20*consistency+.20*coverage)


def reference_scores(query, catalog, *, pooled=True, patch_weight=.25, geometry_weight=.15, evidence=None):
    coarse = []
    candidates = {}
    for reference in catalog:
        ref = reference.features
        cls = float(query.cls @ ref.cls)
        foreground = float(query.pooled @ ref.pooled) if pooled else None
        similarity = cls if foreground is None else .58*cls + .42*foreground
        coarse.append((similarity, reference, cls, foreground))
        candidates[reference.class_id] = max(candidates.get(reference.class_id, -1.), similarity)
    shortlist = set(sorted(candidates, key=candidates.get, reverse=True)[:max(8, math.ceil(len(candidates)*.6))])
    visited = {}
    out = {}
    for coarse_score, ref, cls, foreground in sorted(coarse, key=lambda row: -row[0]):
        similarity = coarse_score
        label = ref.class_id
        if visited.get(label, 0) >= 2:
            continue
        visited[label] = visited.get(label, 0) + 1
        patch = layout = coverage = local = geometry = None
        if patch_weight and label in shortlist:
            patch, layout, coverage = _local_scores(query, ref.features)
            local = patch*(.60+.20*layout+.20*coverage)
            similarity = (1.-patch_weight)*similarity + patch_weight*local
        else:
            # Same score scale for classes outside the local comparison budget.
            similarity *= 1.-.35*patch_weight
        if geometry_weight and (geometry := geometry_score(query.geometry, ref.features.geometry)) is not None:
            similarity = (1.-geometry_weight)*similarity+geometry_weight*geometry
        if evidence is not None and (label not in evidence or similarity > out[label]):
            evidence[label] = dict(raw_match=similarity, cls_cosine=cls, foreground_cosine=foreground,
                                   coarse_score=coarse_score, patch_cosine=patch, layout_score=layout,
                                   patch_coverage=coverage, local_score=local, geometry_score=geometry)
        out[label] = max(out.get(label, -1.), similarity)
    return out


def probability(scores, temperature=.09):
    if not scores:
        return {}
    values = np.array(list(scores.values()))
    scores_exp = np.exp((values-values.max())/temperature)
    return dict(zip(scores, (scores_exp/scores_exp.sum()).tolist()))


def fuse(views):
    total = sum(weight for scores, weight in views if scores)
    result = {}
    for scores, weight in views:
        for label, score in scores.items():
            result[label] = result.get(label, 0.) + score*weight/total
    return result


def score_features(features, catalog, *, geometry=True, evidence=None):
    if not catalog:
        return features.head
    reference = probability(reference_scores(features, catalog, geometry_weight=.15 if geometry else 0., evidence=evidence))
    # Keep the current classifier available when only some classes have references.
    coverage = len(set(reference) & set(features.head)) / max(1, len(features.head))
    fused = fuse([(features.head, 1.), (reference, .8+coverage)])
    if evidence is not None:
        for label,row in evidence.items():
            row.update(reference_softmax=reference[label], lora_score=features.head.get(label),
                       classification_score=fused[label])
    return fused


def top_three(scores, names):
    return [{'class_id': label, 'name': names.get(label, label), 'score': score}
            for label, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:3]]
