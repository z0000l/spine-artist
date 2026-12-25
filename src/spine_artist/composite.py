"""CPU setup-pose composition and visibility-aware colour projection.

Geometry comes from posing.mjs and the vendored Spine runtime's public API.
Python never invokes Node. Coordinates are world y-up, atlas UV top-down. Sampling
is bilinear, at pixel centres; no gamma conversion is applied (like the game's shaders).
The four Spine blend factors operate on premultiplied framebuffer channels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import math

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class Composite:
    image: Image.Image
    geometry: dict
    pages: dict[str, Image.Image]
    density: float
    frame: tuple[float, float, float, float]
    layers: list[dict]
    inverse: list[dict]


@dataclass
class ComposeCache:
    """Reusable converted pages and attachment samples for one fixed frame and scale."""
    frame: tuple[float, float, float, float]
    screen_scale: float
    textures: dict[str, np.ndarray] = field(default_factory=dict)
    samples: dict[tuple, tuple[tuple[int, int, int, int], np.ndarray] | None] = field(default_factory=dict)


def attachment_key(a: dict) -> tuple:
    """Hashable identity of an attachment's geometry, UVs, colours, page and blend mode."""
    return (
        a['region']['page'],
        a['blend'],
        tuple(a['vertices']),
        tuple(a['uvs']),
        tuple(a['triangles']),
        tuple(a.get('slotColor', (1, 1, 1, 1))),
        tuple(a.get('attachmentColor', (1, 1, 1, 1))),
        tuple(a.get('skeletonColor', (1, 1, 1, 1))),
    )


def _rgba(image):
    return np.asarray(image.convert('RGBA'), dtype=np.float32) / 255


def _sample(array, xy):
    """Bilinear sample at centre coordinates; clamp to texture borders."""
    x = np.clip(xy[..., 0] - .5, 0, array.shape[1] - 1)
    y = np.clip(xy[..., 1] - .5, 0, array.shape[0] - 1)
    ix, iy = x.astype(int), y.astype(int)
    jx, jy = np.minimum(ix + 1, array.shape[1] - 1), np.minimum(iy + 1, array.shape[0] - 1)
    fx, fy = (x - ix)[..., None], (y - iy)[..., None]
    return ((array[iy, ix] * (1 - fx) + array[iy, jx] * fx) * (1 - fy)
            + (array[jy, ix] * (1 - fx) + array[jy, jx] * fx) * fy)


_AT_ONCE = 1 << 17     # pixels


def _tri_map_box(vertices, targets, triangles, box):
    """Rasterize affine triangle maps inside `box` (x0, y0, x1, y1). Shared edges are written once per attachment."""
    x0, y0, x1, y1 = box
    result = np.full((max(0, y1 - y0), max(0, x1 - x0), 2), np.nan, np.float32)
    ids = np.asarray(triangles, int).reshape(-1, 3)
    if not len(ids) or not result.size:
        return result
    v, t = vertices[ids], targets[ids]
    lo = np.maximum(np.floor(v.min(1)).astype(int), (x0, y0))
    hi = np.minimum(np.ceil(v.max(1)).astype(int), (x1, y1))
    matrix = np.stack((v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=2)
    some = np.flatnonzero((hi > lo).all(1) & (np.abs(np.linalg.det(matrix)) >= 1e-10))
    if not len(some):
        return result
    v, t, lo, wide = v[some], t[some], lo[some], (hi - lo)[some]
    inverse = np.linalg.inv(matrix[some])
    counts = wide.prod(1)
    # as many triangles at a time as the pixels of their boxes come to _AT_ONCE
    for some in np.split(np.arange(len(counts)), np.flatnonzero(np.diff((np.cumsum(counts) - 1) // _AT_ONCE)) + 1):
        n = counts[some]
        of = np.repeat(some, n)
        y, x = np.divmod(np.arange(len(of)) - np.repeat(np.cumsum(n) - n, n), wide[of, 0])
        x += lo[of, 0]
        y += lo[of, 1]
        dx, dy = x + .5 - v[of, 0, 0], y + .5 - v[of, 0, 1]
        a = dx * inverse[of, 0, 0] + dy * inverse[of, 0, 1]
        b = dx * inverse[of, 1, 0] + dy * inverse[of, 1, 1]
        x -= x0
        y -= y0
        inside = np.flatnonzero((np.minimum(a, b) >= -1e-6) & (a + b <= 1 + 1e-6))
        # (written backwards: of two triangles on a pixel the first keeps it)
        inside = inside[~np.isfinite(result[y[inside], x[inside], 0])][::-1]
        first, second, third = t[of[inside]].transpose(1, 0, 2)
        result[y[inside], x[inside]] = first + a[inside, None] * (second - first) + b[inside, None] * (third - first)
    return result


def _tri_map(vertices, targets, triangles, size, window=None):
    """Rasterize affine triangle maps. Shared edges are written once per attachment.

    With `window` (x0, y0, x1, y1), only that part of the raster is made and returned.
    """
    return _tri_map_box(vertices, targets, triangles, window if window is not None else (0, 0, size[0], size[1]))


def _window(vertices, size) -> tuple[int, int, int, int]:
    """The part of a raster of `size` any triangle of `vertices` can reach: (x0, y0, x1, y1)."""
    if not len(vertices):
        return 0, 0, 0, 0
    lo = np.maximum(np.floor(vertices.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(vertices.max(0)).astype(int), size)
    if np.any(hi <= lo):
        return 0, 0, 0, 0
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


def _sample_window(part, origin, shape, xy):
    """`_sample` of an array of `shape` that is `part` from `origin` (y, x) on and zero elsewhere."""
    x = np.clip(xy[..., 0] - .5, 0, shape[1] - 1)
    y = np.clip(xy[..., 1] - .5, 0, shape[0] - 1)
    ix, iy = x.astype(int), y.astype(int)
    jx, jy = np.minimum(ix + 1, shape[1] - 1), np.minimum(iy + 1, shape[0] - 1)
    fx, fy = (x - ix)[..., None], (y - iy)[..., None]

    def at(yy, xx):
        ly, lx = yy - origin[0], xx - origin[1]
        ok = (ly >= 0) & (ly < part.shape[0]) & (lx >= 0) & (lx < part.shape[1])
        out = np.zeros(yy.shape + part.shape[2:], part.dtype)
        out[ok] = part[ly[ok], lx[ok]]
        return out

    return ((at(iy, ix) * (1 - fx) + at(iy, jx) * fx) * (1 - fy)
            + (at(jy, ix) * (1 - fx) + at(jy, jx) * fx) * fy)


class _Inverse(dict):
    """One attachment's inverse map; ``visibility`` (the page's size) is made when it is first asked for."""

    def __missing__(self, key):
        if key != 'visibility':
            raise KeyError(key)
        value = np.zeros(self.page_shape, bool)
        value[self['y'], self['x']] = self['visible']
        self[key] = value
        return value


def _blend(dst, src, mode, *, jacobian=True):
    a = src[..., 3:4]
    if mode == 0:  # ONE, ONE_MINUS_SRC_ALPHA
        out = src + dst * (1 - a)
        if not jacobian:
            return np.clip(out, 0, 1), None, None
        gain, tail = np.broadcast_to(a, src[..., :3].shape), np.broadcast_to(1 - a, src[..., :3].shape)
    elif mode == 1:  # ONE, ONE
        out = src + dst
        if not jacobian:
            return np.clip(out, 0, 1), None, None
        gain, tail = np.broadcast_to(a, src[..., :3].shape), np.ones_like(src[..., :3])
    elif mode == 2:  # DST_COLOR, ONE_MINUS_SRC_ALPHA
        out = src * dst + dst * (1 - a)
        if not jacobian:
            return np.clip(out, 0, 1), None, None
        gain, tail = a * dst[..., :3], src[..., :3] + 1 - a
    elif mode == 3:  # ONE, ONE_MINUS_SRC_COLOR
        out = src + dst * (1 - src)
        if not jacobian:
            return np.clip(out, 0, 1), None, None
        gain, tail = a * (1 - dst[..., :3]), 1 - src[..., :3]
    else:
        raise ValueError(f'Unknown Spine blend mode: {mode}')
    unclipped = (out[..., :3] >= 0) & (out[..., :3] <= 1)
    return np.clip(out, 0, 1), gain * unclipped, tail * unclipped


def _blend_alpha(dst_a, src_a, mode):
    """Alpha channel of `_blend(dst, src, mode)` (identical across all four Spine blend modes)."""
    if mode in (0, 3):
        out = src_a + dst_a * (1 - src_a)
    elif mode == 1:
        out = src_a + dst_a
    elif mode == 2:
        out = src_a * dst_a + dst_a * (1 - src_a)
    else:
        raise ValueError(f'Unknown Spine blend mode: {mode}')
    return np.clip(out, 0, 1)


def _screen_box(a, left, top, screen_scale, width, height):
    """`(box, screen)`: an attachment's vertices on screen and the clipped `(x0, y0, x1, y1)` of its triangles,
    None when nothing of it lands there."""
    v = np.asarray(a['vertices'], np.float32).reshape(-1, 2)
    if not np.isfinite(v).all():
        raise ValueError('Non-finite geometry')
    screen = (v - (left, top)) * (screen_scale, -screen_scale)
    tris = np.asarray(a['triangles']).reshape(-1, 3)
    if not len(tris):
        return None, screen
    sv = screen[tris]
    ax0 = max(0, int(math.floor(float(sv[..., 0].min()))))
    ay0 = max(0, int(math.floor(float(sv[..., 1].min()))))
    ax1 = min(width, int(math.ceil(float(sv[..., 0].max()))))
    ay1 = min(height, int(math.ceil(float(sv[..., 1].max()))))
    if ax1 <= ax0 or ay1 <= ay0:
        return None, screen
    return (ax0, ay0, ax1, ay1), screen


def _rasterize_attachment(a, spec, page, textures, left, top, screen_scale, width, height, *,
                          need_map=False, samples=None):
    """Rasterize one attachment inside its clipped screen bounding box.

    Returns `(box, sample_box, mapping_box, screen, uv, tint)` where `box` is `(x0, y0, x1, y1)` or `None`
    when nothing lands on screen. When `need_map` is False and `samples` is given, caches `(box, sample_box)`.
    """
    if abs(page.width / page.height - spec['width'] / spec['height']) > 1e-6:
        raise ValueError('Atlas page aspect ratio mismatch')
    key = attachment_key(a) if (samples is not None and not need_map) else None
    if key is not None and key in samples:
        cached = samples[key]
        if cached is None:
            return None, None, None, None, None, None
        return cached[0], cached[1], None, None, None, None
    box, screen = _screen_box(a, left, top, screen_scale, width, height)
    uv = np.asarray(a['uvs'], np.float32).reshape(-1, 2) * page.size
    if box is None:
        if key is not None:
            samples[key] = None
        return None, None, None, screen, uv, None
    ax0, ay0, ax1, ay1 = box
    mapping_box = _tri_map_box(screen, uv, np.asarray(a['triangles']).reshape(-1, 3), box)
    mask = np.isfinite(mapping_box[..., 0])
    if not mask.any() and not need_map:
        if key is not None:
            samples[key] = None
        return None, None, None, screen, uv, None
    tex = textures.get(a['region']['page'])
    if tex is None:
        tex = textures[a['region']['page']] = _rgba(page)
    sample_box = np.zeros((ay1 - ay0, ax1 - ax0, 4), np.float32)
    tint = np.prod([a.get(k, [1, 1, 1, 1]) for k in ('slotColor', 'attachmentColor', 'skeletonColor')], axis=0)
    if mask.any():
        sample_box[mask] = _sample(tex, mapping_box[mask])
        if spec.get('pma', False):
            sample_box[..., :3] = np.divide(sample_box[..., :3], sample_box[..., 3:4],
                                            out=np.zeros_like(sample_box[..., :3]), where=sample_box[..., 3:4] > 0)
        sample_box *= tint
        sample_box[..., :3] *= sample_box[..., 3:4]
    if key is not None:
        samples[key] = (box, sample_box)
    return box, sample_box, mapping_box, screen, uv, tint


def _to_rgba_u8(framebuffer: np.ndarray) -> np.ndarray:
    straight = framebuffer.copy()
    straight[..., :3] = np.divide(straight[..., :3], straight[..., 3:4],
                                  out=np.zeros_like(straight[..., :3]), where=straight[..., 3:4] > 0)
    return np.uint8(np.rint(np.clip(straight, 0, 1) * 255))


def _resolve_frame(geometry: dict, frame, density: float, *, check_attachments: bool = True):
    if not math.isfinite(density) or density <= 0:
        raise ValueError('Density must be positive')
    attachments = geometry['attachments']
    if check_attachments:
        if not attachments:
            raise ValueError('No visible region or mesh attachments')
        all_v = np.concatenate([np.asarray(a['vertices']).reshape(-1, 2) for a in attachments])
        if not np.isfinite(all_v).all():
            raise ValueError('Non-finite geometry')
    if frame is None:
        all_v = np.concatenate([np.asarray(a['vertices']).reshape(-1, 2) for a in attachments])
        frame = (math.floor(all_v[:, 0].min()) - 4, math.floor(all_v[:, 1].min()) - 4,
                 math.ceil(all_v[:, 0].max()) + 4, math.ceil(all_v[:, 1].max()) + 4)
    left, bottom, right, top = frame
    screen_scale = density * geometry.get('textureDensity', 1.)
    width, height = math.ceil((right - left) * screen_scale), math.ceil((top - bottom) * screen_scale)
    if min(width, height) <= 0 or width * height > 32_000_000:
        raise ValueError('Invalid or excessive composite frame')
    return tuple(frame), screen_scale, width, height


def compose_alpha(geometry: dict, pages: dict[str, Image.Image], *,
                  frame: tuple[float, float, float, float], density: float = 1.,
                  attachments: list[dict] | None = None,
                  textures: dict[str, np.ndarray] | None = None,
                  cache: ComposeCache | None = None,
                  base_alpha: tuple[tuple[int, int, int, int], np.ndarray] | None = None):
    """Compose only alpha (0..1 float32) of `attachments` within their union screen bounding box.

    Returns `((bx0, by0, bx1, by1), alpha_box)` or `base_alpha` when nothing draws on screen.
    When `base_alpha` is given, starts from it and blends `attachments` on top in order.
    """
    atts = geometry['attachments'] if attachments is None else attachments
    if not atts:
        return base_alpha
    frame, screen_scale, width, height = _resolve_frame(geometry, frame, density, check_attachments=False)
    left, _, _, top = frame
    specs = {p['name']: p for p in geometry['pages']}
    use_cache = cache is not None and (tuple(frame), screen_scale) == (cache.frame, cache.screen_scale)
    tex_cache = cache.textures if use_cache else (textures if textures is not None else {})
    sample_cache = cache.samples if use_cache else None
    items = []
    for a in atts:
        page = pages[a['region']['page']]
        spec = specs[a['region']['page']]
        box, sample_box, *_ = _rasterize_attachment(
            a, spec, page, tex_cache, left, top, screen_scale, width, height,
            need_map=False, samples=sample_cache,
        )
        if box is not None:
            items.append((box, sample_box[..., 3], a['blend']))
    if not items:
        return base_alpha
    boxes = [item[0] for item in items]
    if base_alpha is not None:
        boxes.append(base_alpha[0])
    bx0 = min(b[0] for b in boxes)
    by0 = min(b[1] for b in boxes)
    bx1 = max(b[2] for b in boxes)
    by1 = max(b[3] for b in boxes)
    out = np.zeros((by1 - by0, bx1 - bx0), np.float32)
    if base_alpha is not None:
        x0, y0, x1, y1 = base_alpha[0]
        out[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0] = base_alpha[1]
    for (ax0, ay0, ax1, ay1), src_a, mode in items:
        view = out[ay0 - by0:ay1 - by0, ax0 - bx0:ax1 - bx0]
        view[...] = _blend_alpha(view, src_a, mode)
    return (bx0, by0, bx1, by1), out


def compose(geometry: dict, pages: dict[str, Image.Image], *, density=1., frame=None,
            inverse=True, textures: dict[str, np.ndarray] | None = None,
            cache: ComposeCache | None = None) -> Composite:
    """Compose straight RGBA and map every drawn texture texel back to the composite.

    Density 1 is official texture pixels; geometry.textureDensity maps world units. Explicit frame
    is (left, bottom, right, top), shared across expressions and arbitrary outputs.
    Inverse entries are sparse page coordinates; off-frame texels are present but
    invisible. Translucent overlaps retain visibility where their colour contributes.
    """
    attachments = geometry['attachments']
    specs = {p['name']: p for p in geometry['pages']}
    frame, screen_scale, width, height = _resolve_frame(geometry, frame, density)
    left, _, _, top = frame
    use_cache = cache is not None and (frame, screen_scale) == (cache.frame, cache.screen_scale)
    tex_cache = cache.textures if use_cache else (textures if textures is not None else {})
    sample_cache = cache.samples if (use_cache and not inverse) else None
    layers = []
    if not inverse:
        drawn = []
        for a in attachments:
            page = pages[a['region']['page']]
            spec = specs[a['region']['page']]
            box, sample_box, *_ = _rasterize_attachment(
                a, spec, page, tex_cache, left, top, screen_scale, width, height,
                need_map=False, samples=sample_cache,
            )
            if box is not None:
                drawn.append((box, sample_box, a['blend']))
        if not drawn:
            image = Image.new('RGBA', (width, height), (0, 0, 0, 0))
        else:
            bx0 = min(b[0][0] for b in drawn)
            by0 = min(b[0][1] for b in drawn)
            bx1 = max(b[0][2] for b in drawn)
            by1 = max(b[0][3] for b in drawn)
            fb = np.zeros((by1 - by0, bx1 - bx0, 4), np.float32)
            for (ax0, ay0, ax1, ay1), sample_box, mode in drawn:
                view = fb[ay0 - by0:ay1 - by0, ax0 - bx0:ax1 - bx0]
                view[...] = _blend(view, sample_box, mode, jacobian=False)[0]
            box_u8 = _to_rgba_u8(fb)
            if (bx0, by0, bx1, by1) == (0, 0, width, height):
                image = Image.fromarray(box_u8)
            else:
                full_u8 = np.zeros((height, width, 4), np.uint8)
                full_u8[by0:by1, bx0:bx1] = box_u8
                image = Image.fromarray(full_u8)
        return Composite(image, geometry, pages, density, frame, layers, [])

    framebuffer = np.zeros((height, width, 4), np.float32)
    for a in attachments:
        page = pages[a['region']['page']]
        spec = specs[a['region']['page']]
        if abs(page.width / page.height - spec['width'] / spec['height']) > 1e-6:
            raise ValueError('Atlas page aspect ratio mismatch')
        if a['blend'] not in (0, 1, 2, 3):
            raise ValueError(f"Unknown Spine blend mode: {a['blend']}")
        v = np.asarray(a['vertices'], np.float32).reshape(-1, 2)
        screen = (v - (left, top)) * (screen_scale, -screen_scale)
        uv = np.asarray(a['uvs'], np.float32).reshape(-1, 2) * page.size
        # everything is worked out where the attachment can be drawn only: outside it nothing maps, the sample is
        # clear and every blend leaves what is there
        wx0, wy0, wx1, wy1 = _window(screen[np.unique(np.asarray(a['triangles']))] if len(a['triangles']) else screen[:0], (width, height))
        mapping = _tri_map(screen, uv, a['triangles'], (width, height), (wx0, wy0, wx1, wy1))
        mask = np.isfinite(mapping[..., 0])
        tex = tex_cache.get(a['region']['page'])
        if tex is None:
            tex = tex_cache[a['region']['page']] = _rgba(page)
        sample = np.zeros(mask.shape + (4,), np.float32)
        sample[mask] = _sample(tex, mapping[mask])
        if spec.get('pma', False):
            sample[..., :3] = np.divide(sample[..., :3], sample[..., 3:4], out=np.zeros_like(sample[..., :3]), where=sample[..., 3:4] > 0)
        tint = np.prod([a.get(k, [1, 1, 1, 1]) for k in ('slotColor', 'attachmentColor', 'skeletonColor')], axis=0)
        sample *= tint
        sample[..., :3] *= sample[..., 3:4]
        ys, xs = np.nonzero(mask)
        if len(ys):
            by0, by1, bx0, bx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            y0, y1, x0, x1 = by0 + wy0, by1 + wy0, bx0 + wx0, bx1 + wx0
            sample = sample[by0:by1, bx0:bx1]
            out, gain, tail = _blend(framebuffer[y0:y1, x0:x1], sample, a['blend'])
            framebuffer[y0:y1, x0:x1] = out
            gain *= tint[:3]
        else:
            by0 = by1 = bx0 = bx1 = y0 = y1 = x0 = x1 = 0
            sample = sample[:0, :0]
            gain = tail = np.zeros((0, 0, 3), np.float32)
        # kept only where the attachment is drawn: outside it nothing maps, gain is 0 and tail 1
        sample = sample.copy()
        layers.append({'box': (y0, y1, x0, x1), 'map': mapping[by0:by1, bx0:bx1].copy(), 'alpha': sample[..., 3],
                       'gain': np.array(gain), 'tail': np.array(tail), 'screen': screen, 'uv': uv, 'sample': sample})
    image = Image.fromarray(_to_rgba_u8(framebuffer))
    maps = []
    if inverse:
        transmission = np.ones((height, width, 3), np.float32)
        alphas = {}
        for a, layer in reversed(list(zip(attachments, layers))):
            page = pages[a['region']['page']]
            ux0, uy0, ux1, uy1 = _window(layer['uv'][np.unique(np.asarray(a['triangles']))] if len(a['triangles']) else layer['uv'][:0], page.size)
            mapping = _tri_map(layer['uv'], layer['screen'], a['triangles'], page.size, (ux0, uy0, ux1, uy1))
            yy, xx = np.nonzero(np.isfinite(mapping[..., 0]))
            xy = mapping[yy, xx]
            yy, xx = yy + uy0, xx + ux0
            inside = (xy[:, 0] >= .5) & (xy[:, 0] <= width - .5) & (xy[:, 1] >= .5) & (xy[:, 1] <= height - .5)
            y0, y1, x0, x1 = layer['box']
            gain = _sample_window(layer['gain'] * transmission[y0:y1, x0:x1], (y0, x0), (height, width), xy)
            alpha = _sample(framebuffer[..., 3:4], xy)
            if a['region']['page'] not in alphas:
                alphas[a['region']['page']] = np.asarray(page.getchannel('A'))
            texalpha = alphas[a['region']['page']][yy, xx] > 0
            visible = inside & texalpha & (gain.max(-1) > 1e-4)
            entry = _Inverse({'x': xx, 'y': yy, 'xy': xy, 'visible': visible, 'gain': gain, 'alpha': alpha})
            entry.page_shape = (page.height, page.width)
            maps.append(entry)
            transmission[y0:y1, x0:x1] *= layer['tail']
        maps.reverse()
    return Composite(image, geometry, pages, density, tuple(frame), layers, maps)


def compose_over(geometry: dict, pages: dict[str, Image.Image], cache: ComposeCache, under: list[dict],
                 picture: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """What `compose` draws of `geometry` on the cache's frame, made from `picture`, its RGBA of the attachments
    `under` there.

    Returns `(rgba, box)`: outside `box` (x0, y0, x1, y1) the two are the same, None when they are everywhere. Only
    the box is composed: the pixels elsewhere get the same draws in the same order.
    """
    attachments = geometry['attachments']
    specs = {p['name']: p for p in geometry['pages']}
    left, bottom, right, top = cache.frame
    screen_scale = cache.screen_scale       # the picture's, whatever density the attachments' pages have
    width, height = math.ceil((right - left) * screen_scale), math.ceil((top - bottom) * screen_scale)
    matched = SequenceMatcher(None, [attachment_key(a) for a in under], [attachment_key(a) for a in attachments],
                              autojunk=False).get_matching_blocks()
    changed, i, j = [], 0, 0
    for block in matched:       # (the last one is empty, at both ends)
        changed += under[i:block.a] + attachments[j:block.b]
        i, j = block.a + block.size, block.b + block.size
    boxes = [box for box in (_screen_box(a, left, top, screen_scale, width, height)[0] for a in changed) if box]
    if not boxes:
        return picture, None
    x0, y0 = (min(b[n] for b in boxes) for n in (0, 1))
    x1, y1 = (max(b[n] for b in boxes) for n in (2, 3))
    framebuffer = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    for a in attachments:
        near = _screen_box(a, left, top, screen_scale, width, height)[0]
        if near is None or near[0] >= x1 or near[2] <= x0 or near[1] >= y1 or near[3] <= y0:
            continue
        box, sample_box, *_ = _rasterize_attachment(
            a, specs[a['region']['page']], pages[a['region']['page']], cache.textures, left, top, screen_scale,
            width, height, samples=cache.samples)
        if box is None:
            continue
        ax0, ay0, ax1, ay1 = box
        bx0, by0, bx1, by1 = max(ax0, x0), max(ay0, y0), min(ax1, x1), min(ay1, y1)
        view = framebuffer[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
        view[...] = _blend(view, sample_box[by0 - ay0:by1 - ay0, bx0 - ax0:bx1 - ax0], a['blend'], jacobian=False)[0]
    out = picture.copy()
    out[y0:y1, x0:x1] = _to_rgba_u8(framebuffer)
    return out, (x0, y0, x1, y1)


def movement_check(official, generated, *, density=1., min_iou=.96, max_offset=3.) -> dict:
    """Reject moved silhouettes or internal line maps. Thresholds are explicit.

    Symmetric nearest-line distance uses a capped Chebyshev distance in official
    pixels; p95 detects local moved features that a global centroid can hide.
    This diagnostic cannot certify semantic/text fidelity or successful registration.
    """
    a = _rgba(official)
    b = _rgba(generated.resize(official.size, Image.Resampling.LANCZOS))
    ma, mb = a[..., 3] >= .5, b[..., 3] >= .5
    union = (ma | mb).sum()
    iou = float((ma & mb).sum() / union) if union else 1.
    def lines(c):
        gray = c[..., :3] @ np.array([.299, .587, .114])
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
        return ((gx + gy) > .16) & (c[..., 3] > .9)
    def offsets(source, target):
        distance = np.full(source.shape, math.ceil(max_offset * density * 4) + 1, np.float32)
        expanded = Image.fromarray(np.uint8(target) * 255)
        for n in range(int(distance.max())):
            hit = np.asarray(expanded) > 0
            distance[hit] = np.minimum(distance[hit], n)
            expanded = expanded.filter(ImageFilter.MaxFilter(3))
        return distance[source] / density
    la, lb = lines(a), lines(b)
    values = np.concatenate((offsets(la, lb), offsets(lb, la)))
    offset = float(np.percentile(values, 95)) if len(values) else 0.
    flags = []
    if iou < min_iou:
        flags.append('silhouette_moved')
    if offset > max_offset:
        flags.append('features_moved')
    return {'silhouette_iou': iou, 'line_offset_p95_px': offset, 'min_iou': min_iou,
            'max_offset_px': max_offset, 'flags': flags}


LAYER_KEYS = ('map', 'gain', 'tail', 'screen', 'uv', 'sample')     # (a layer's alpha is its sample's)
INVERSE_KEYS = ('x', 'y', 'xy', 'visible', 'gain', 'alpha')


def save(c: Composite, folder) -> None:
    """Keep a composite in `folder` (made anew; its pages are not kept): one file per kind of array, so `load` maps
    them instead of reading them."""
    import json
    import os
    import shutil
    import tempfile
    from pathlib import Path

    folder = Path(folder)
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=folder.name + '-', dir=folder.parent))
    try:
        meta = {'geometry': c.geometry, 'density': c.density, 'frame': list(c.frame),
                'boxes': [list(map(int, layer['box'])) for layer in c.layers], 'pages': [list(e.page_shape) for e in c.inverse],
                'shapes': {}}
        np.save(tmp / 'image.npy', np.asarray(c.image))
        for prefix, keys, items in (('layer', LAYER_KEYS, c.layers), ('inverse', INVERSE_KEYS, c.inverse)):
            for key in keys:
                arrays = [np.asarray(item[key]) for item in items]
                meta['shapes'][f'{prefix}-{key}'] = [list(a.shape) for a in arrays]
                dtype = arrays[0].dtype if arrays else np.float32
                if key in ('x', 'y'):
                    dtype = np.int32       # (texel places: a page is far smaller than 2^31 texels wide)
                # (written piece by piece: the composite is not held twice)
                out = np.lib.format.open_memmap(tmp / f'{prefix}-{key}.npy', mode='w+', dtype=dtype,
                                                shape=(sum(a.size for a in arrays),))
                at = 0
                for a in arrays:
                    out[at: at + a.size] = a.ravel()
                    at += a.size
                out.flush()
                del out
        (tmp / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
        if folder.exists():
            shutil.rmtree(folder)
        os.replace(tmp, folder)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def load(folder, pages: dict[str, Image.Image]) -> Composite:
    """A composite `save` kept, drawn with `pages`; its arrays are mapped from the files, read-only."""
    import json
    from pathlib import Path

    folder = Path(folder)
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))

    def parts(prefix: str, key: str) -> list[np.ndarray]:
        flat = np.load(folder / f'{prefix}-{key}.npy', mmap_mode='r')
        out, at = [], 0
        for shape in meta['shapes'][f'{prefix}-{key}']:
            n = int(np.prod(shape))
            out.append(flat[at: at + n].reshape(shape))
            at += n
        return out

    layers = [{'box': tuple(box)} for box in meta['boxes']]
    for key in LAYER_KEYS:
        for layer, a in zip(layers, parts('layer', key)):
            layer[key] = a
    for layer in layers:
        layer['alpha'] = layer['sample'][..., 3]
    inverse = [_Inverse() for _ in meta['pages']]
    for key in INVERSE_KEYS:
        for entry, a in zip(inverse, parts('inverse', key)):
            entry[key] = a
    for entry, shape in zip(inverse, meta['pages']):
        entry.page_shape = tuple(shape)
    image = Image.fromarray(np.load(folder / 'image.npy'))
    return Composite(image, meta['geometry'], pages, meta['density'], tuple(meta['frame']), layers, inverse)
