# Measures whether the patient moved between two IR frames.
#
# Hand it two frames from the same camera angle and it reports two numbers:
#
#   outline overlap  how much the two body outlines agree, 0 to 1
#   pixel shift      how far the image slid, in pixels
#
# Neither number is thrown off by the skin slowly warming or cooling.
#
# Only ever compare frames from the SAME camera angle. Across angles, the rig's
# own rotation reads as patient movement.
#
# No camera, no Qt, no SDK - just numpy and OpenCV, so it runs anywhere and can
# be tested without hardware.

from dataclasses import dataclass, field

import cv2
import numpy as np

# How much two body outlines must agree for a pair of frames to count as the
# same pose. Below this, the patient moved. Measurements in the Spec Guide.
MIN_IOU = 0.97

# How far the whole image may slide between frames. Secondary to the outline
# check, which is what catches a patient turning in place. Measurements in the
# Spec Guide.
MAX_SHIFT_PX = 2.0

# Tells "didn't move" apart from "couldn't tell". A blank or blown-out frame
# gives phase correlation nothing to lock onto, and the near-zero shift it
# returns would otherwise pass as a still patient. Measurements in the Spec Guide.
MIN_CONFIDENCE = 0.01

@dataclass
class Thresholds:
    """Limits a burst must satisfy to be kept."""

    min_iou: float = MIN_IOU
    max_shift_px: float = MAX_SHIFT_PX
    min_confidence: float = MIN_CONFIDENCE
    # How many consecutive failing pairs before the burst is rejected. 
    consecutive_failures: int = 2


@dataclass
class PairResult:
    """One frame compared against the burst's reference frame."""

    index: int
    iou: float
    dx: float
    dy: float
    shift_px: float
    confidence: float
    passed: bool
    reasons: list = field(default_factory=list)


@dataclass
class BurstResult:
    """Verdict for a whole burst captured at one camera position."""

    passed: bool
    pairs: list = field(default_factory=list)
    keeper: int = 0  # index of the frame to keep when passed
    reasons: list = field(default_factory=list)

    @property
    def worst_iou(self) -> float:
        return min((p.iou for p in self.pairs), default=1.0)

    @property
    def worst_shift(self) -> float:
        return max((p.shift_px for p in self.pairs), default=0.0)

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"{verdict}  IoU {self.worst_iou:.3f} (min {MIN_IOU})  "
            f"shift {self.worst_shift:.2f} px (max {MAX_SHIFT_PX})"
        )


def to_uint8(frame: np.ndarray) -> np.ndarray:
    """Per-frame min-max stretch to 8-bit.

    Stretching each frame on its own is deliberate: it removes the slow warming
    and cooling of the skin over a session, so drift cannot look like motion.
    """
    if frame.dtype == np.uint8:
        return frame
    return cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def body_mask(frame: np.ndarray) -> np.ndarray:
    """Boolean mask of the warm body against the cooler room.

    frame  temperature array, raw counts, or an 8-bit display image. The cut is
           chosen by Otsu from the frame's own histogram, so the absolute units
           do not matter.

    """
    # blurred is a 5x5 Gaussian blur of the frame, converted to 8-bit. It is used to reduce noise before thresholding.
    blurred = cv2.GaussianBlur(to_uint8(frame), (5, 5), 0)

    #mask is a binary mask of the warm body against the cooler room, obtained by Otsu's thresholding on the blurred frame.
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # kernel is a 5x5 square structuring element used for morphological operations. The mask is opened and closed to remove small noise and fill small holes.
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Keep only the largest warm region.
    #
    # Otsu splits the histogram in two and everything on the warm side becomes
    # "body", so a heated platform, a lamp, or a hand reaching in all join the
    # mask. None of them move when the patient does, so they hold the overlap
    # up and make real motion read as smaller than it is.
    #
   
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 2:                       # background, plus more than one region
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    return mask > 0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two body masks. 1.0 means identical."""
    union = int((a | b).sum())
    if union == 0:
        return 0.0
    return float((a & b).sum()) / union


def pixel_shift(a: np.ndarray, b: np.ndarray):
    """How far frame b slid relative to frame a.

    Returns (dx, dy, magnitude, confidence), all in pixels except confidence.
    Phase correlation works on the frequency-domain pattern rather than raw
    values, so warming and cooling do not register as movement. It measures
    translation only - not rotation, not a change of viewpoint.
    """
    fa = to_uint8(a).astype(np.float32)
    fb = to_uint8(b).astype(np.float32)

    # The Hanning window reduces edge effects in the Fourier transform. It is a 2D window of the same size as the frames, with values that taper to zero at the edges. This helps to minimize artifacts in the phase correlation result.
    window = cv2.createHanningWindow((fa.shape[1], fa.shape[0]), cv2.CV_32F)
    
    (dx, dy), confidence = cv2.phaseCorrelate(fa, fb, window)
    return dx, dy, float(np.hypot(dx, dy)), float(confidence)


def compare(reference, frame, index=1, thresholds=None):
    """Run both checks on one pair of frames from the same camera position."""
    thresholds = thresholds or Thresholds()

    iou = mask_iou(body_mask(reference), body_mask(frame))
    dx, dy, shift, confidence = pixel_shift(reference, frame)

    reasons = []
    if iou < thresholds.min_iou:
        reasons.append(f"outline moved (IoU {iou:.3f} < {thresholds.min_iou})")
    if shift > thresholds.max_shift_px:
        reasons.append(f"image slid {shift:.2f} px (max {thresholds.max_shift_px})")
    if confidence < thresholds.min_confidence:
        reasons.append(f"shift unreliable (confidence {confidence:.3f})")

    return PairResult(index, iou, dx, dy, shift, confidence, not reasons, reasons)


def check_burst(frames, thresholds=None) -> BurstResult:
    """Decide whether a burst from one camera position is usable.

    frames  list of 2+ frames captured back to back at ONE position, oldest
            first. Temperature arrays in degrees C, or 8-bit display images.

    Every frame is compared against the first. The burst is rejected once
    `consecutive_failures` pairs fail in a row, which keeps one noisy frame
    (or a shutter event) from costing a whole capture.
    """
    thresholds = thresholds or Thresholds()

    if len(frames) < 2:
        return BurstResult(False, [], 0, ["need at least 2 frames to detect motion"])

    reference = frames[0]
    pairs = [
        compare(reference, frame, i, thresholds)
        for i, frame in enumerate(frames[1:], start=1)
    ]

    # Never ask for more consecutive failures than there are pairs to fail: a
    # two-frame burst yields one pair, and requiring two in a row there would
    # silently disable rejection altogether.
    required = max(1, min(thresholds.consecutive_failures, len(pairs)))

    run = 0
    for pair in pairs:
        run = run + 1 if not pair.passed else 0
        if run >= required:
            failing = [p for p in pairs if not p.passed]
            return BurstResult(False, pairs, 0, failing[-1].reasons)

    # Clean burst. The frames are aligned, so the middle one is as good as any
    # and sits furthest from any settling wobble at the edges of the window.
    return BurstResult(True, pairs, len(frames) // 2, [])
