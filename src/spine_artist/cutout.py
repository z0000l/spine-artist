"""The alpha of an edited portrait.

An image model edits the portrait on a flat ground and gives the picture back on a ground of about that colour. The
alpha of the result is the official one where the edit kept the official pixels, and where it changed them it is
worked out here from the picture itself.

The ground is a key colour (`key_colour`): a saturated green, blue or magenta that the official picture shows least of
(as a rule none), so that the ground is told from the figure by its colour alone (`key_cut`). A pixel is as transparent
as it shows the key: its key channels stand above the others by as much as the ground's do (ground), by none (figure),
or by a share of that (a soft edge, a thin strand of hair: the two mixed), and its colour is the mix with the ground
taken out. On the figure's edge a brown, blue or purple hides ground in it: how much is told by how the outlines of the
colours beside it look. The model shades the ground a little where it redraws the figure (a shadow, the ghost of the
old clothes), and tints the shade a little: a portrait stands on no floor, so what is a shade of the key away from the
figure tells the ground's own colour around it, and the shade is ground as well. A ground of grey cannot be told this
way from grey hair, white clothes, shadows and soft edges, all of which are greys too. What is left standing alone, a
pixel or two, goes (`dust`).

The key the still was laid on is recorded with it (`renders.json`): every function here takes it as `ground`.

Only numpy and Pillow, and no import of the package, so the app can run this text in the Spine Artist it finds
installed.
"""
import numpy as np
from PIL import Image, ImageFilter

# the key grounds an edit is drawn on (green, blue and magenta screens): the one the official picture shows least of
KEYS = ((0, 177, 64), (0, 71, 187), (187, 0, 187))
KEY_LEAST = 48          # a ground is a key when its key channels stand at least this far above the others (0..255)
KEY_SHOWN = 8           # a colour of the official picture shows a key when its key channels stand above by more
KEY_NEAR = 8            # within this of the ground's own standing a pixel is ground: noise, a faint glow, a ghost line
KEY_SPILL = 8           # ...and with this much of it or less it is figure: the key's light on it, noise in the darks
SHADE = 12              # a shade of the key (the key darker or lighter, `shades`) has no more grey in it than this,
SHADE_SCALE = (0.4, 1.3)    # ...is the key's colour scaled by a factor in this range,
SHADE_TURN = 12         # ...and its hue turned by at most this many degrees (the model tints the shadows it draws)
SHADE_CLEAR = 3         # a shade at least this many px from anything else tells the ground's colour around it
THIN = 1 / 90           # a line in the shade no wider than this share of the longer side that shows less of the key
THIN_LESS = 0.1         # ...than the shade on both sides of it, by this share of the key, is a strand of the figure
CLOTH = 1 / 150        # a patch that shows some of the key, evenly, over more than this share of the longer side
CLOTH_LESS = 0.75      # ...each way and less of it than this share of what the ground shows, is the figure's own (a
CLOTH_EVEN = 0.06      # garment of the key's hue), even when it changes by up to this share of the ground's within it
VEIL = 0.0015          # a dark shade of the key that outlines shut off from the ground, over this share of the picture
VEIL_SCALE = (0.1, 0.75)   # ...scaled to a factor in this range is black gauze over the ground, not a shadow on it (the
VEIL_GREY = 24         # ...gaps a model shades between strands and limbs are smaller or lighter): so much grey at most
PRIOR_REACH = 16        # the figure's own colour in a mixed pixel is told by the colours seen within this many px...
PRIOR_STEP = 4          # ...looked at this many px apart (and every px of the nearest few)
PRIOR_ALIKE = 0.002     # ...each the more as the pixel lies on the line from the ground to it (1 - cosine, a scale)
PRIOR_PLAIN = 0.1       # ...against a colour that shows none of the key, of this weight (a colour seen right there: 1)
PRIOR_LEAST = 24        # a colour this close to the ground's (largest channel) tells nothing
EDGE = 4                # a pixel this near one that is mostly ground is a mix with it, however little key it shows
EDGE_GREY = 16          # ...but for the core of a grey strand (its channels no further apart), which hides none
LINE_GREEN = 0.04       # an outline shows less green than the mean of red and blue, by this share of its own light
EDIT_DIFF = 6           # a pixel counts as changed by the edit above this difference from the official one (0..255)
NEAR_EVEN = 2           # one within it is drawn anew in nearly the same colour, not kept, where the pixels around it
NEAR_REACH = 3          # ...(so many px each way) are off by more than this on the whole: a kept one is off by noise
DUST = 8                # a detached piece of new alpha that weighs less than this many px in all is dust


def _grow(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.copy()
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            out[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] |= \
                mask[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return out


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected component labels from row runs and union-find (numpy plus a small Python loop over runs)."""
    h, w = mask.shape
    parent: list[int] = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    runs = []
    prev: list[tuple[int, int, int]] = []
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        cur = []
        j = 0
        for x0, x1 in zip(starts.tolist(), ends.tolist()):
            rid = len(parent)
            parent.append(rid)
            while j < len(prev) and prev[j][1] <= x0:
                j += 1
            k = j
            while k < len(prev) and prev[k][0] < x1:
                ra, rb = find(rid), find(prev[k][2])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                k += 1
            cur.append((x0, x1, rid))
            runs.append((y, x0, x1, rid))
        prev = cur
    labels = np.zeros((h, w), dtype=np.int32)
    roots: dict[int, int] = {}
    for y, x0, x1, rid in runs:
        labels[y, x0:x1] = roots.setdefault(find(rid), len(roots) + 1)
    return labels, len(roots)


def _wide(mask: np.ndarray, r: int, grow: bool) -> np.ndarray:
    """`mask` grown (or shrunk) by `r` px, by a square window."""
    size = 2 * r + 1
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(image.filter(ImageFilter.MaxFilter(size) if grow else ImageFilter.MinFilter(size))) > 127


def ground_colour(picture: np.ndarray) -> np.ndarray:
    """The flat colour `picture` (H, W, 3) is drawn on, as its border shows."""
    edge = np.concatenate([picture[0], picture[-1], picture[:, 0], picture[:, -1]])
    return np.median(edge, axis=0).astype(np.float32)


def key_sides(ground) -> tuple[np.ndarray, np.ndarray] | None:
    """The key channels of a `ground` colour (0..255) and the others (two bool masks of the three channels), or None
    when the ground is no key: its key channels stand less than KEY_LEAST above the others (a grey)."""
    ground = np.asarray(ground, np.float32)
    high = ground > (ground.max() + ground.min()) / 2
    if not high.any() or ground[high].min() - ground[~high].max() < KEY_LEAST:
        return None
    return high, ~high


def _sides(ground) -> tuple[np.ndarray, np.ndarray]:
    """`key_sides` of a `ground` that must be a key (ValueError otherwise)."""
    sides = key_sides(ground)
    if sides is None:
        raise ValueError(f'{tuple(ground)} is no key colour')
    return sides


def excess(rgb: np.ndarray, sides: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """How far the key channels of `rgb` (..., 3) stand above the others (`key_sides`); 0 or less where it shows none
    of the key (any grey, and every colour whose largest channel is not a key channel)."""
    return rgb[..., sides[0]].min(-1) - rgb[..., sides[1]].max(-1)


def shades(picture: np.ndarray, ground) -> np.ndarray:
    """Where `picture` (H, W, 3, 0..255) shows a shade of the key colour `ground` (bool): the key darker or lighter (its
    colour scaled by a factor in SHADE_SCALE), its hue turned by up to SHADE_TURN degrees (the model tints the shadows
    it draws on the ground: a shadow a little bluer than a green key is the ground's all the same), and no more grey in
    it than SHADE (white, a grey or a colour of the figure mixed in raises its smallest channel; black mixed in does
    not, so the soft edge of a dark outline is a shade too)."""
    ground = np.asarray(ground, np.float32)
    low = picture.min(-1)
    chroma, hue = picture - low[..., None], ground - ground.min()
    scale = picture @ ground / float(ground @ ground)
    turn = chroma @ hue / np.maximum(np.linalg.norm(chroma, axis=-1) * np.linalg.norm(hue), 1e-6)
    return ((low - ground.min() <= SHADE) & (turn >= np.cos(np.radians(SHADE_TURN)))
            & (scale >= SHADE_SCALE[0]) & (scale <= SHADE_SCALE[1]))


def thin_lines(shown: np.ndarray, level: float) -> np.ndarray:
    """Where the key `shown` by each pixel (H, W, `excess`) dips in a line narrower than THIN of the longer side (bool):
    below what it is on both sides of the line by more than THIN_LESS of the ground's own `level`. A strand of hair a
    few px wide, drawn soft, is a shade of the key all through (`shades`); a shadow on the ground is broader."""
    reach = max(1, round(max(shown.shape) * THIN / 2))
    flat = np.uint8(np.clip(shown, 0, 255))
    closed = _extreme(_extreme(flat, reach, np.maximum), reach, np.minimum)
    return np.float32(closed) - np.float32(flat) > THIN_LESS * level


def _local_max(values: np.ndarray, reach: int) -> np.ndarray:
    """The largest of `values` (H, W, 0..255) within `reach` px of each pixel, 0 where there is none."""
    picture = Image.fromarray(np.uint8(np.ceil(np.clip(values, 0, 255))))
    return np.asarray(picture.filter(ImageFilter.MaxFilter(2 * reach + 1)), np.float32)


def own_hue(shown: np.ndarray, key: np.ndarray, shade: np.ndarray, soft: np.ndarray | None) -> np.ndarray:
    """Where the figure itself is of the key's hue (bool), a green garment on a green key: patches broader than any soft
    edge (CLOTH) that show the key evenly and clearly less than the ground does (`shown` against `key`, H, W, `excess`),
    are no `shade` of the key, and that the official picture did not have as a glow (`soft`, bool)."""
    some = (shown > KEY_SPILL) & (shown < CLOTH_LESS * key) & ~shade
    # looked for on a quarter of the size, and drawn at the whole
    few = [v[::4, ::4] for v in (shown, key, some)]
    if soft is not None:
        few[2] = few[2] & ~soft
    picture = Image.fromarray(np.uint8(np.clip(few[0], 0, 255)))
    spread = np.asarray(picture.filter(ImageFilter.MaxFilter(3)), np.float32)
    spread = spread - np.asarray(picture.filter(ImageFilter.MinFilter(3)), np.float32)
    reach = max(1, round(max(shown.shape) * CLOTH / 8))
    core = _wide(few[2] & (spread < CLOTH_EVEN * few[1]), reach, False)
    if not core.any():
        return np.zeros(shown.shape, bool)
    # out to where the patch ends: its own folds, and up to its soft edge
    core = np.repeat(np.repeat(_wide(core, 2 * reach, True), 4, 0), 4, 1)[:shown.shape[0], :shown.shape[1]]
    core &= _wide(some, 3, False)
    # and the pixels of its rim that show no more of the key than it does: whole ones
    return core | (some & (shown < _local_max(np.where(core, shown, 0), 4) + CLOTH_EVEN / 2 * key))


def veils(picture: np.ndarray, ground, shown: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Where black gauze is drawn over the ground (bool): the key through black is a shade of it, as a shadow on the
    ground is, but gauze is a part of the figure with an outline around it, where a shadow runs out into the open ground
    (`shown` by `excess`, H, W, and the thin `lines` in it, `thin_lines`)."""
    hue = np.asarray(ground, np.float32)
    low = picture.min(-1)
    scale = picture @ hue / float(hue @ hue)
    chroma, hue = picture - low[..., None], hue - hue.min()
    turn = chroma @ hue / np.maximum(np.linalg.norm(chroma, axis=-1) * np.linalg.norm(hue), 1e-6)
    tint = (low <= VEIL_GREY) & (turn >= np.cos(np.radians(SHADE_TURN))) & (shown > 2 * KEY_SPILL) & ~lines
    tint &= (scale >= VEIL_SCALE[0]) & (scale <= SHADE_SCALE[1])
    # a third of the size tells the pieces: an outline a px wide shuts one off, as it is three wide in what is left
    few = _wide(tint, 1, False)[::3, ::3]
    if not (few & (scale[::3, ::3] < VEIL_SCALE[1])).any():
        return np.zeros(tint.shape, bool)
    pieces, count = _label(few)
    size = np.bincount(pieces.ravel(), minlength=count + 1)
    dark = np.bincount(pieces.ravel(), (scale[::3, ::3] < VEIL_SCALE[1]).ravel(), minlength=count + 1)
    veil = (size >= VEIL * few.size) & (dark > 0.9 * size)
    veil[0] = False
    found = np.repeat(np.repeat(veil[pieces], 3, 0), 3, 1)[:tint.shape[0], :tint.shape[1]]
    return _wide(found, 4, True) & tint


def key_colour(base: np.ndarray) -> tuple[int, int, int]:
    """The key of KEYS that the official RGBA `base` (0..255) shows least of: the fewest of its drawn pixels show it
    by more than KEY_SHOWN (the first of KEYS on a tie)."""
    drawn = base[..., :3][base[..., 3] >= 128].astype(np.float32)
    shown = [int((excess(drawn, key_sides(key)) > KEY_SHOWN).sum()) for key in KEYS]
    return KEYS[shown.index(min(shown))]


def _extreme(values: np.ndarray, reach: int, most) -> np.ndarray:
    """The largest (`most` np.maximum) or smallest (np.minimum) of `values` (H, W) within `reach` px each way."""
    for axis in (0, 1):
        # the extreme of the stretch that starts at each pixel, of twice the length each time
        run = np.pad(values, [(reach, reach) if i == axis else (0, 0) for i in (0, 1)], mode='edge')
        run, size, long = np.moveaxis(run, axis, 0), 1, 2 * reach + 1
        while size < long:
            step = min(size, long - size)
            run, size = most(run[:-step], run[step:]), size + step
        values = np.moveaxis(run, 0, axis)
    return values


def _fill(rgb: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Every pixel of `rgb` (H, W, 3) given the mean colour of the `where` pixels (bool) in the smallest block around it
    that holds some: a pyramid of halved sizes."""
    def half(a):
        a = np.pad(a, [(0, a.shape[0] % 2), (0, a.shape[1] % 2)] + [(0, 0)] * (a.ndim - 2))
        return a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]
    weight = where.astype(np.float32)
    levels = [(rgb * weight[..., None], weight)]
    while min(levels[-1][1].shape) > 1:
        levels.append((half(levels[-1][0]), half(levels[-1][1])))
    out = np.zeros_like(levels[-1][0])
    for colour, weight in reversed(levels):
        h, w = weight.shape
        up = np.repeat(np.repeat(out, 2, 0), 2, 1)[:h, :w] if out.shape[:2] != (h, w) else out
        out = np.where(weight[..., None] > 0, colour / np.maximum(weight, 1e-9)[..., None], up)
    return out


def _offsets() -> list[tuple[int, int]]:
    """Where `_share_of` looks for colours: every px of the nearest few, and every PRIOR_STEP px up to PRIOR_REACH."""
    near = {(y, x) for y in range(-2, 3) for x in range(-2, 3)}
    far = {(y, x) for y in range(-PRIOR_REACH, PRIOR_REACH + 1, PRIOR_STEP)
           for x in range(-PRIOR_REACH, PRIOR_REACH + 1, PRIOR_STEP) if y * y + x * x <= PRIOR_REACH ** 2}
    return sorted((near | far) - {(0, 0)})


def _lean(colour: np.ndarray, sides) -> np.ndarray:
    """How far the key channels of `colour` (..., 3) stand above the others, mean to mean: below 0 for a colour that
    shows the opposite hue. A mix of two colours shows the same mix of it, which `excess` only does between greys."""
    return colour[..., sides[0]].mean(-1) - colour[..., sides[1]].mean(-1)


def _share_of(picture: np.ndarray, around: np.ndarray, where: np.ndarray, seen: list,
              sides) -> tuple[np.ndarray, np.ndarray]:
    """The share of the figure in each `where` pixel of `picture`, a mix of the ground `around` it and the figure's own
    colour (all H, W, ...), and how much of the key that colour shows (`excess`; above 0 only beside a garment of the
    key's hue): a mean over the colours `seen` near the pixel (pairs of an H, W, 3 colour and where it is seen, bool)
    that it lies between the ground and, each weighed by how near it is and how closely the pixel lies on the line from
    the ground to it, and the colour of an outline (PRIOR_PLAIN), which a px or two wide shows its own nowhere."""
    ys, xs = np.nonzero(where)
    h, w = where.shape
    d = picture[ys, xs] - around[ys, xs]
    dd = (d * d).sum(-1)
    weight, share, own, much = np.zeros((4, len(ys)), np.float32)
    tone = np.zeros((len(ys), 3), np.float32)
    sigma2 = 2 * (PRIOR_REACH / 2) ** 2
    for oy, ox in _offsets():
        yy, xx = np.clip(ys + oy, 0, h - 1), np.clip(xs + ox, 0, w - 1)
        far = np.exp(-(oy * oy + ox * ox) / sigma2)
        for colour, at in seen:
            c = colour[yy, xx]
            g = c - around[ys, xs]
            dg = (d * g).sum(-1)
            # the pixel lies between the ground and the colour, not beyond it, and the colour is no shade of the ground
            fits = at[yy, xx] & (np.abs(g).max(-1) >= PRIOR_LEAST) & (dg >= dd)
            cos = dg / np.sqrt(np.maximum(dd * (g * g).sum(-1), 1e-6))
            near = far * np.exp((cos - 1) / PRIOR_ALIKE) * fits
            share += near * dd / np.maximum(dg, 1e-6)
            own += near * excess(c, sides)
            weight += near
            if colour is picture:
                tone += (far * at[yy, xx] / np.maximum(c.mean(-1), KEY_LEAST))[:, None] * c
                much += far * at[yy, xx]
    # an outline is a darker shade of what it goes around, of the same hue, but for a green, which gets no green one.
    # How much of the pixel is ground is then told by its lean alone, which mixes as the colours do
    tone = np.where(much[:, None] > 0, tone / np.maximum(much, 1e-6)[:, None], 1)
    tone[:, 1] = np.minimum(tone[:, 1], (tone[:, 0] + tone[:, 2]) / 2) - LINE_GREEN
    lean = _lean(tone, sides)
    off = [_lean(c, sides) - lean * c.mean(-1) for c in (picture[ys, xs], around[ys, xs])]
    share += PRIOR_PLAIN * np.clip(1 - off[0] / np.maximum(off[1], KEY_LEAST), 0, 1)
    weight += PRIOR_PLAIN
    out_share, out_own = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    out_share[ys, xs], out_own[ys, xs] = share / weight, own / weight
    return out_share, out_own


def key_cut(picture: np.ndarray, ground, official: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The alpha (H, W, 0..1) and straight colour (H, W, 3, 0..255) of `picture` (H, W, 3, 0..255) edited on the key
    colour `ground`: a pixel is as transparent as it shows the key of the ground around it, beyond what the figure's
    own colour there shows of it.

    The ground around a pixel is what the nearest shades of the key (`shades`, of the key as the picture's border shows
    it: the model draws the key a little off) show that lie at least SHADE_CLEAR px from anything else: a shade, not
    the key itself, as the model darkens and tints the ground where it redraws the figure (a shadow, the ghost of the
    old clothes); none closer, as the soft edge of a dark outline is a shade of the key too; and no thin line in the
    shade (`thin_lines`), which is a strand of the figure and not its ground.

    A pixel is a mix of the ground and the figure's own colour, and how much of the key that colour shows is told by the
    colours seen near it that the pixel lies between the ground and (`_share_of`): the official RGBA `official`
    (0..255) where it has any alpha (the glow the edit drew again a little aside), and the picture's figure that shows
    no key. A pink glow shows less of a green key than a grey of the same share does; taken for grey, it comes out a
    grey smudge. A pixel showing the key by as much as the ground, give or take KEY_NEAR, is transparent; one showing
    it by no more than the figure's colour does, give or take KEY_SPILL, is opaque, but within EDGE px of the ground,
    where it is a mix as well; between, the alpha is the share of the figure in it, and the colour is the pixel's with
    the ground taken out and no key left in it. The share is at least what keeps that colour a colour (no channel
    beyond 0..255, give or take KEY_SPILL: in a channel the key leaves at 0, the ground around a pixel may stand a
    level above it, which says nothing of the figure).
    """
    sides = _sides(ground)
    ground = ground_colour(picture)
    shade = shades(picture, ground)
    shown = excess(picture, sides)
    level = max(float(excess(ground, sides)), KEY_LEAST)
    lines = thin_lines(shown, level)
    veil = veils(picture, ground, shown, lines)
    shade &= ~veil
    clear = shade & ~_wide(~shade | lines, SHADE_CLEAR, True)
    around = _fill(picture, clear) if clear.any() else np.broadcast_to(ground, picture.shape)
    key = np.maximum(excess(around, sides), KEY_LEAST)
    # brown, blue or purple hides a good part of ground in it: on the figure's edge no colour says it is none
    edge = _wide(shown > key / 2, EDGE, True)
    leaning = _lean(picture, sides)
    core = (picture.max(-1) - picture.min(-1) <= EDGE_GREY) & (leaning <= _extreme(leaning, 1, np.minimum) + 1)
    seen = [(picture, (shown <= KEY_SPILL) & (~edge | core))]
    if official is not None:
        seen.append((official[..., :3].astype(np.float32), official[..., 3] > 0.02 * 255))
    soft = None
    if official is not None:
        half = ((official[..., 3] > 0.02 * 255) & (official[..., 3] < 0.9 * 255))[::4, ::4]
        soft = _wide(_wide(half, 1, False), 1 + PRIOR_REACH // 4, True)
    own_cloth = own_hue(shown, key, shade | veil, soft) & ~veil
    if not np.array_equal(sides[0], (False, True, False)):
        # through black, a blue or a purple key is the colour of navy or purple cloth, worn far more than gauze is
        own_cloth, veil = own_cloth | veil, np.zeros_like(veil)
    if own_cloth.any():
        # the old clothes' colour tells nothing where a new garment of the key's hue took their place
        beside = _wide(own_cloth, PRIOR_REACH // 2, True)
        seen = [(colour, at if colour is picture else at & ~beside) for colour, at in seen]
        seen.append((picture, own_cloth))
    between = ((shown > KEY_SPILL) | edge) & (shown < key - KEY_NEAR) & ~own_cloth & ~veil
    share, own = _share_of(picture, around, between, seen, sides)
    span = key - own
    d = picture - around
    # in a mix, at least the share that keeps the figure's colour within 0..255, give or take the noise KEY_SPILL: held
    # to 0..255 exactly, a pixel a level below a ground of 1 in the key's empty channel would be all figure
    least = np.where(d > 0, d / (255 + KEY_SPILL - around), -d / (around + KEY_SPILL)).max(-1)
    # ...and no more than a colour with nothing of the key in it leaves of the ground's lean: a tint on the ground
    # takes a channel below the ground's own as well, and is no figure
    least = np.minimum(least, 1 - leaning / np.maximum(_lean(around, sides), KEY_LEAST))
    mixed = np.where(between, np.maximum(share, np.clip(least, 0, 1)), np.clip(1 - shown / key, 0, 1))
    mixed = np.where(own_cloth, 1, mixed)
    alpha = np.clip((mixed * span - KEY_NEAR) / (span - KEY_NEAR - KEY_SPILL), 0, 1)
    colour = around + d / np.maximum(mixed, 0.02)[..., None]
    colour[..., sides[0]] -= np.maximum(excess(colour, sides) - np.maximum(own, 0), 0)[..., None]
    alpha, colour = np.where(own_cloth, 1, alpha), np.where(own_cloth[..., None], picture, colour)
    return alpha.astype(np.float32), np.clip(colour, 0, 255)


def _off(base: np.ndarray, picture: np.ndarray, ground) -> np.ndarray:
    """What the edited `picture` (H, W, 3, 0..255) is off by from the official RGBA `base` (0..255) laid on the key
    colour `ground` the edit was made on."""
    official = base[..., 3] / 255
    ground = np.asarray(ground, np.float32)
    return picture - (base[..., :3] * official[..., None] + ground * (1 - official[..., None]))


def changed_mask(base: np.ndarray, picture: np.ndarray, ground) -> np.ndarray:
    """Where the edited `picture` (H, W, 3, 0..255) differs from the official RGBA `base` (0..255) laid on the key
    colour `ground` the edit was made on, by more than EDIT_DIFF, grown by two px (bool)."""
    return _grow(np.abs(_off(base, picture, ground)).max(-1) > EDIT_DIFF, 2)


def drawn_near(base: np.ndarray, picture: np.ndarray, ground) -> np.ndarray:
    """Where the edited `picture` is within EDIT_DIFF of the official `base`, as `changed_mask` takes them, and yet
    drawn anew (bool): new skin in nearly the colour of the old. Its shading runs through what is near and what is not,
    so the official pixels would stand in it as patches. Told by what the pixels around that are near too are off by on
    the whole, which is little where a kept pixel was only saved or scaled again."""
    off = _off(base, picture, ground)
    near = np.abs(off).max(-1) <= EDIT_DIFF

    def total(values):
        size = 2 * NEAR_REACH + 1
        sums = np.pad(values, (NEAR_REACH + 1, NEAR_REACH)).cumsum(0, np.float64).cumsum(1)
        return sums[size:, size:] - sums[:-size, size:] - sums[size:, :-size] + sums[:-size, :-size]

    count = np.maximum(total(near), 1)
    return near & np.any([np.abs(total(off[..., c] * near)) > NEAR_EVEN * count for c in range(3)], axis=0)


def dust(alpha: np.ndarray) -> np.ndarray:
    """The detached pieces of `alpha` (0..1) that weigh less than DUST px in all (bool): a pixel or two that the key
    left standing beside the figure. A piece is what shows (alpha above 0.1) with at most a px between
    its parts, so the dots of a broken line are one piece."""
    shows = alpha > 0.1
    pieces, count = _label(_wide(shows, 1, True))
    weight = np.bincount(pieces.ravel(), weights=np.where(shows, alpha, 0).ravel(), minlength=count + 1)
    light = weight < DUST
    light[0] = False
    return light[pieces]


def _cut(base: np.ndarray, picture: np.ndarray, ground) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`recover_alpha`'s alpha and changed pixels, and the colour that goes with them."""
    _sides(ground)
    official = base[..., 3] / 255
    changed = changed_mask(base, picture, ground)
    if not changed.any():
        return official, changed, base[..., :3]
    changed |= drawn_near(base, picture, ground)
    fresh, colour = key_cut(picture, ground, base)
    alpha = np.where(changed, fresh, official)
    return np.where(changed & dust(alpha), 0.0, alpha).astype(np.float32), changed, colour


def recover_alpha(base: np.ndarray, picture: np.ndarray, ground) -> tuple[np.ndarray, np.ndarray]:
    """The alpha (H, W float, 0..1) of the edited `picture` (H, W, 3, 0..255) and where it differs from the official
    picture (bool), given the official RGBA `base` (0..255) and the key colour `ground` the still was laid on: the
    official alpha where the edit kept the official pixels, the key's (`key_cut`) where it changed them, and nothing
    of what is left standing alone there (`dust`)."""
    return _cut(base, picture, ground)[:2]


def cut_out(base: np.ndarray, picture: np.ndarray, ground) -> np.ndarray:
    """The RGBA (0..255) of an edited `picture` (H, W, 3, 0..255) edited on the key colour `ground`: official pixels
    where the edit kept them, and where it changed them the key's alpha and colour (`key_cut`)."""
    alpha, changed, colour = _cut(base, picture, ground)
    rgb = np.where(changed[..., None], colour, base[..., :3])
    return np.concatenate([rgb, (alpha * 255)[..., None]], axis=-1)
