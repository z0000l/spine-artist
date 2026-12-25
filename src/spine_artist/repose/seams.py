"""Where a drawing meets what the rig lays over it: a line that both of them have is to be there once."""

from __future__ import annotations

import cv2
import numpy as np

from .masks import blobs, disc, far, grow, ink, wear

ASTRAY = 10         # px that a drawing may have the outline of the rig's own paint aside
OWN = 3             # px at the rig's edge that its own outline takes up
ROUND_IT, ALONG = 6, .6     # px round a pixel of a line, and so much of the line there is as far from the edge when it runs along it
SHORT = 12          # px: a smaller bit of a line tells nothing
RIM = 2             # px of soft rim a line has
AT_A_TIP = .5       # of a line as long as the edge that it runs along: beside a mere tip it is no outline of that
ALIKE = 30.         # levels: what lies between the two lines is no farther from the rig's paint within its own


def doubled(drawn: np.ndarray, over: np.ndarray, own: np.ndarray, ahead: np.ndarray | None = None) -> np.ndarray:
    """Where a drawing has the outline of what the rig lays over it once more, a little beside that: the whole of that line with its soft
    rim, and all that lies between the two. (Taken away by its colour, pixel by pixel, a row of dots would stay of it.) What is
    farther in the drawing is a line of its own, as that of a collar, when the outline is where it should be or other paint lies between.

    Args:
        drawn: The drawing, also where the rig's paint will lie over it.
        over: Where that will.
        own: The rig's own picture.
        ahead: All that the rig has there, also where a limb lies before it: round that `over` has an edge that is none.
    """
    out = over & False
    aside = np.where(over, -far(~over), far(over))      # px from the edge, less than none under the rig's paint
    band = np.abs(aside) <= ASTRAY
    if ahead is not None:
        rim = over & ~wear(over, 1)
        real = rim & grow(ahead & ~wear(ahead, 1), 2)
        band &= far(real) <= far(rim & ~real)
    if not band.any():
        return out
    rows, cols = np.nonzero(band)
    at = tuple(slice(max(0, line.min() - ASTRAY), line.max() + ASTRAY + 1) for line in (rows, cols))
    aside, within, picture, rig = aside[at], band[at], drawn[at], own[at]
    lines = ink(picture) & within
    near, beside = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ROUND_IT + 1,) * 2).astype(np.float32), np.zeros(lines.shape, np.float32)
    count = lambda mask: cv2.filter2D(mask.astype(np.float32), -1, near, borderType=cv2.BORDER_CONSTANT)
    for level in range(-ASTRAY, ASTRAY + 1):
        here = lines & (np.rint(aside) == level)
        if here.any():
            beside[here] = count(lines & (np.abs(aside - level) <= 1.5))[here]
    labels, stats = blobs(lines & (beside > ALONG * count(lines)) & (aside > -OWN))
    runs = [n for n in range(1, len(stats)) if stats[n, 4] >= SHORT]
    # (her finger's outline comes near the tip of a lock, and leaves it again)
    nearest = cv2.distanceTransformWithLabels((~over[at]).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    runs = [n for n in runs if (aside[labels == n] <= 0).mean() > .5
            or len(np.unique(nearest[labels == n])) >= AT_A_TIP * np.hypot(*stats[n, 2:4])]
    middle = {n: float(np.median(aside[labels == n])) for n in runs}
    wipe = np.zeros(lines.shape, bool)
    for n in runs:
        line = labels == n
        about = grow(line, ASTRAY)
        nearer = [m for m in runs if middle[m] < middle[n] - OWN and (about & (labels == m)).any()]
        if nearer and sum((grow(labels == m, ASTRAY) & line).sum() for m in nearer) > .5 * line.sum():
            continue
        if middle[n] > OWN + 1:
            between = about & (aside > 0) & (aside < middle[n] - OWN / 2)
            inside = about & (aside < max(-OWN, aside[about].min() / 2)) & (aside > -ASTRAY)       # (a thin lock has only its middle)
            if between.any() and inside.any() and np.abs(np.median(picture[between], 0) - np.median(rig[inside], 0)).max() > ALIKE:
                continue
        ends = cv2.dilate(np.where(line, aside, -ASTRAY).astype(np.float32), disc(ASTRAY))
        wipe |= (aside > 0) & (aside <= ends + RIM) & grow(line, round(max(middle[n], 0)) + OWN)
    out[at] = wipe
    return out
