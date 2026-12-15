"""Shape registry: the kinds of data SiteScope stores, and how each is shown.

A *shape* is a kind of data with one viewer (image, 360 image, video, point cloud, audio, ...).
Payloads on the robot (cameras, LiDAR, thermal cameras, ...) are sorted by the shapes they
produce, never by device, so SiteScope has no per-device code. See PAYLOAD_DATA_PLAN.md.

The stored value of a shape is ``file_assets.media_type``. The four original values
(image / video / pointcloud / pdf) are unchanged; ``pointcloud`` keeps its name even though the
plan calls the shape "3D".

Each shape belongs to one explorer *group* (a tab). The four original groups always show; the
others only when there is data. Files whose shape has no viewer land in the "Download only"
group. Any stored value this registry does not know is treated as ``other``.

Phase 2 builds the robot capability checks on this registry (it replaces ``SUPPORTED_OUTPUTS``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

OTHER = "other"


@dataclass(frozen=True)
class Shape:
    key: str  # stored value of file_assets.media_type
    label: str  # singular, for one file ("360° image")
    group: str  # explorer group / tab key ("images")
    viewer: str | None  # which viewer opens it; None = download only
    canonical_extension: str  # used when the upload has no usable extension
    bucket: str  # "images" | "pointclouds" | "pdfs" (see upload/common.py)

    @property
    def has_viewer(self) -> bool:
        return self.viewer is not None


@dataclass(frozen=True)
class Group:
    key: str  # tab key, also the key in explorer responses ("images", "audio", ...)
    label: str  # tab label ("Images")
    always_show: bool  # the original four tabs always show, the rest only with data
    download_only: bool = False


SHAPES: dict[str, Shape] = {
    s.key: s
    for s in (
        Shape("image", "Image", "images", "image", ".jpg", "images"),
        Shape("image360", "360° image", "images", "panorama", ".jpg", "images"),
        Shape("video", "Video", "videos", "video", ".mp4", "images"),
        Shape("video360", "360° video", "videos", "video", ".mp4", "images"),
        Shape("pointcloud", "Point cloud", "pointclouds", "pointcloud", ".laz", "pointclouds"),
        Shape("pdf", "Document", "pdfs", "pdf", ".pdf", "pdfs"),
        Shape("audio", "Audio", "audio", "audio", ".wav", "images"),
        # Numbers go to the measurements table and are shown by the measurements viewer
        # (table + chart). A file of this shape (e.g. a CSV export) is listed in the same
        # tab with a download link.
        Shape("measurements", "Measurement file", "measurements", "measurements", ".csv", "images"),
        Shape(OTHER, "Download only", "other", None, ".bin", "images"),
    )
}

GROUPS: dict[str, Group] = {
    g.key: g
    for g in (
        Group("images", "Images", True),
        Group("videos", "Videos", True),
        Group("pointclouds", "Point clouds", True),
        Group("pdfs", "PDFs", True),
        Group("audio", "Audio", False),
        Group("measurements", "Measurements", False),
        Group("other", "Download only", False, download_only=True),
    )
}

# The four groups every explorer response has always carried as named fields.
CORE_GROUPS: tuple[str, ...] = ("images", "videos", "pointclouds", "pdfs")


def is_known(media_type: str | None) -> bool:
    return bool(media_type) and media_type in SHAPES


def shape_for(media_type: str | None) -> Shape:
    """The registry entry for a stored value; unknown values count as ``other``."""
    return SHAPES.get(media_type or "", SHAPES[OTHER])


def group_for(media_type: str | None) -> str:
    return shape_for(media_type).group


def allowed_media_types() -> frozenset[str]:
    return frozenset(SHAPES)


def registry_payload() -> dict:
    """The registry as JSON for the frontend (GET /api/files/shapes)."""
    return {
        "shapes": [{**asdict(s), "has_viewer": s.has_viewer} for s in SHAPES.values()],
        "groups": [asdict(g) for g in GROUPS.values()],
    }
