# SPDX-License-Identifier: Apache-2.0
"""
Image processing utilities for VLM (Vision-Language Model) support.

This module provides functions for loading images from base64 data URIs,
extracting images from OpenAI-format messages, and computing image
hashes for prefix cache deduplication.
"""

import base64
import binascii
import hashlib
import io
import json
import math
import struct
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps

from ..exceptions import InvalidRequestError
from ..settings import get_settings
from .video import _video_url

DEFAULT_MAX_IMAGE_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_IMAGE_SIDE_LENGTH = 2048  # 2048 px
DEFAULT_MAX_AUDIO_BYTES = 100 * 1024 * 1024  # 100 MiB


def get_max_image_bytes() -> int:
    """Return the resolved image payload limit in bytes."""
    try:
        settings = get_settings()
    except RuntimeError:
        return DEFAULT_MAX_IMAGE_BYTES
    return settings.server.max_image_upload_bytes()


def get_max_audio_bytes() -> int:
    """Return the resolved audio payload limit in bytes.

    Mirrors api.audio_routes._max_audio_upload_bytes: an unconfigured or
    invalid max_audio_upload_size falls back to the 100 MiB default rather
    than disabling the limit.
    """
    try:
        settings = get_settings()
    except RuntimeError:
        return DEFAULT_MAX_AUDIO_BYTES
    try:
        return settings.server.max_audio_upload_bytes()
    except (AttributeError, TypeError, ValueError):
        return DEFAULT_MAX_AUDIO_BYTES


def get_max_image_side_length() -> int:
    """Return the resolved image side limit (0 disables resizing)."""
    try:
        settings = get_settings()
    except RuntimeError:
        return DEFAULT_MAX_IMAGE_SIDE_LENGTH
    return settings.server.max_image_side_length


_IMAGE_INPUT_ERROR = (
    "Image inputs must be base64 data URIs "
    "(data:image/...;base64,...). Remote URLs and local file paths are not supported."
)
_AUDIO_INPUT_ERROR = (
    "input_audio.data must be a base64 string or base64 data URI. "
    "Local file paths are not supported."
)


def _decode_base64_data_uri(value: str, *, field: str) -> bytes:
    """Decode a base64 data URI, mapping malformed input to a request error."""
    if not isinstance(value, str):
        raise InvalidRequestError(_IMAGE_INPUT_ERROR, field=field)

    stripped = value.strip()
    if not stripped.startswith("data:"):
        raise InvalidRequestError(_IMAGE_INPUT_ERROR, field=field)

    prefix, separator, encoded = stripped.partition(",")
    prefix_lower = prefix.lower()
    if (
        separator != ","
        or not prefix_lower.startswith("data:image/")
        or ";base64" not in prefix_lower
    ):
        raise InvalidRequestError(
            f"{field} must use a base64 image data URI.",
            field=field,
        )

    # Pre-check base64 encoded length to reject massive inputs before decoding
    max_bytes = get_max_image_bytes()
    if max_bytes > 0:
        max_encoded_len = int(math.ceil(max_bytes * 4 / 3)) + 1024
        if len(encoded) > max_encoded_len:
            raise InvalidRequestError(
                f"{field} image payload exceeds the maximum allowed limit of {max_bytes} bytes.",
                field=field,
            )

    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequestError(
            f"{field} contains invalid base64 data.",
            field=field,
        ) from exc

    if max_bytes > 0 and len(decoded) > max_bytes:
        raise InvalidRequestError(
            f"{field} image payload ({len(decoded)} bytes) exceeds the maximum allowed limit of {max_bytes} bytes.",
            field=field,
        )

    return decoded


def _decode_input_audio_data(data: str, *, field: str = "input_audio.data") -> bytes:
    """Decode input_audio.data without falling back to filesystem paths."""
    stripped = data.strip()
    if stripped.startswith("data:"):
        prefix, separator, encoded = stripped.partition(",")
        if separator != "," or ";base64" not in prefix.lower():
            raise InvalidRequestError(
                f"{field} must use a base64 data URI.",
                field=field,
            )
    else:
        encoded = stripped

    # Enforce the same configured limit as the /v1/audio upload endpoints:
    # the inline chat path must not be an unbounded decode surface just
    # because it bypasses multipart upload handling. Check the encoded
    # length first (4/3 expansion) so oversized payloads are rejected
    # before the decode allocates.
    max_bytes = get_max_audio_bytes()
    if max_bytes > 0:
        max_encoded_len = int(math.ceil(max_bytes * 4 / 3)) + 1024
        if len(encoded) > max_encoded_len:
            raise InvalidRequestError(
                f"{field} audio payload exceeds the maximum allowed limit of {max_bytes} bytes.",
                field=field,
            )

    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidRequestError(_AUDIO_INPUT_ERROR, field=field) from exc

    if max_bytes > 0 and len(decoded) > max_bytes:
        raise InvalidRequestError(
            f"{field} audio payload ({len(decoded)} bytes) exceeds the maximum allowed limit of {max_bytes} bytes.",
            field=field,
        )
    return decoded


def validate_image_data_uri(value: str, *, field: str = "image") -> str:
    """Validate that a request-facing image reference is an inline data URI."""
    _decode_base64_data_uri(value, field=field)
    return value


# Decoded-image cache.
#
# Multi-turn agent loops resend the same historical screenshots on every turn
# (byte-identical base64 data URIs). Decoding a PNG/JPEG is CPU-bound and,
# once the conversation accumulates many screenshots, re-decoding the whole
# history every turn dominates time-to-first-token. Keying the decoded RGB
# image by the hash of its source bytes lets repeated turns reuse prior
# decodes and only decode genuinely new images. Bounded by total decoded
# pixel bytes so the cache cannot grow without limit.
_IMAGE_DECODE_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB

_image_decode_cache: "OrderedDict[str, Image.Image]" = OrderedDict()
_image_decode_cache_bytes = 0
_image_decode_cache_generation = 0
_image_decode_cache_lock = threading.Lock()


def _decoded_pixel_bytes(img: Image.Image) -> int:
    width, height = img.size
    # Pillow stores RGB pixels in four-byte slots, plus one pointer per row.
    return width * height * 4 + height * struct.calcsize("P")


def clear_image_decode_cache() -> int:
    """Drop cache references and return their accounted bytes.

    Active requests retain their images. Decodes started before this clear
    may finish for their callers, but must not repopulate the cache.
    """
    global _image_decode_cache_bytes, _image_decode_cache_generation
    with _image_decode_cache_lock:
        released = _image_decode_cache_bytes
        _image_decode_cache.clear()
        _image_decode_cache_bytes = 0
        _image_decode_cache_generation += 1
        return released


def _cached_image(key: str) -> Image.Image | None:
    with _image_decode_cache_lock:
        hit = _image_decode_cache.get(key)
        if hit is not None:
            _image_decode_cache.move_to_end(key)
        return hit


def load_image(url_or_base64: str, *, field: str = "image_url") -> Image.Image:
    """
    Load an image from a base64 data URI.

    Supports:
    - Data URIs: "data:image/jpeg;base64,..." format

    Decoded images are cached by source-byte hash so that re-sending the
    same image across turns does not re-run the CPU-bound decode.

    Args:
        url_or_base64: Image base64 data URI string

    Returns:
        PIL Image object

    Raises:
        InvalidRequestError: If the input is not a valid image data URI
    """
    img_bytes = _decode_base64_data_uri(url_or_base64, field=field)
    return _load_image_bytes(img_bytes, field=field)


def _decode_downscaled(image: Image.Image) -> Image.Image:
    """Decode an opened image to RGB, downscaled to the max side length.

    Downscaling happens before EXIF orientation and RGB conversion so that
    large images are not held as several full-size copies. The bounding box
    is square, so orienting after the resize gives the same size.
    """
    max_side = get_max_image_side_length()
    if max_side > 0 and (image.width > max_side or image.height > max_side):
        scale = max_side / max(image.width, image.height)
        # Decoder-assisted downscaling (JPEG DCT scaling). It never goes
        # below the requested size; formats without support ignore it.
        image.draft(
            None,
            (
                max(1, math.floor(image.width * scale)),
                max(1, math.floor(image.height * scale)),
            ),
        )
        # Resize only in modes where it filters the way RGB conversion
        # followed by resizing would. Pillow resizes "1" and "P" with
        # NEAREST, premultiplies alpha, and does not resize every mode.
        if image.mode == "1":
            image = image.convert("L")
        elif image.mode not in ("L", "RGB"):
            image = image.convert("RGB")
        resample = getattr(Image, "Resampling", Image).LANCZOS
        image.thumbnail((max_side, max_side), resample=resample)
    # Apply EXIF orientation (phone photos etc.) before returning.
    # Matches mlx-vlm's load_image which calls ImageOps.exif_transpose().
    oriented = ImageOps.exif_transpose(image)
    # Ensure RGB format (RGBA/P/L etc. cause broadcast errors in vision processors)
    return oriented.convert("RGB")


def _load_image_bytes(
    img_bytes: bytes, *, field: str, generation: int | None = None
) -> Image.Image:
    max_bytes = get_max_image_bytes()
    if max_bytes > 0 and len(img_bytes) > max_bytes:
        raise InvalidRequestError(
            f"{field} image payload ({len(img_bytes)} bytes) exceeds the maximum allowed limit of {max_bytes} bytes.",
            field=field,
        )

    key = hashlib.sha256(img_bytes).hexdigest()
    with _image_decode_cache_lock:
        if generation is None:
            generation = _image_decode_cache_generation
    hit = _cached_image(key)
    if hit is not None:
        return hit

    try:
        rgb = _decode_downscaled(Image.open(io.BytesIO(img_bytes)))
    except Image.DecompressionBombError as exc:
        raise InvalidRequestError(
            f"{field} exceeds maximum allowed image resolution (decompression bomb detected).",
            field=field,
        ) from exc
    except Exception as exc:
        raise InvalidRequestError(
            f"{field} does not contain a decodable image.",
            field=field,
        ) from exc

    nbytes = _decoded_pixel_bytes(rgb)
    if nbytes <= _IMAGE_DECODE_CACHE_MAX_BYTES:
        global _image_decode_cache_bytes
        with _image_decode_cache_lock:
            if generation != _image_decode_cache_generation:
                return rgb
            # Another thread may have decoded the same key while we were
            # decoding; reconcile accounting before inserting.
            stale = _image_decode_cache.pop(key, None)
            if stale is not None:
                _image_decode_cache_bytes -= _decoded_pixel_bytes(stale)
            _image_decode_cache[key] = rgb
            _image_decode_cache_bytes += nbytes
            while (
                _image_decode_cache_bytes > _IMAGE_DECODE_CACHE_MAX_BYTES
                and _image_decode_cache
            ):
                _, evicted = _image_decode_cache.popitem(last=False)
                _image_decode_cache_bytes -= _decoded_pixel_bytes(evicted)

    return rgb


def extract_images_from_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Image.Image], List]:
    """Extract images and audio; video parts are rejected.

    See :func:`extract_media_from_messages` for models with native video input.
    """
    return _extract_media(messages, videos=None)


def extract_media_from_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Image.Image], list, list[str]]:
    """Like :func:`extract_images_from_messages`, but also collects videos.

    Returns ``(text_messages, images, audio, videos)``, where ``videos`` holds
    the inline ``data:video/...`` URIs in order of appearance. Decoding is left
    to the caller, which needs the clip as a file for frame sampling.
    """
    videos: list[str] = []
    text_messages, images, audio = _extract_media(messages, videos=videos)
    return text_messages, images, audio, videos


_MEDIA_PART_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "input_audio",
        "audio",
        "audio_url",
        "video",
        "video_url",
        "input_video",
    }
)


def _part_type_of(part: Any) -> Any:
    if isinstance(part, dict):
        return part.get("type")
    return getattr(part, "type", None)


def _part_field(part: Any, name: str, default: Any = None) -> Any:
    if isinstance(part, dict):
        return part.get(name, default)
    return getattr(part, name, default)


def _extract_image_url_str(part: Any) -> str | None:
    image_url_obj = _part_field(part, "image_url")
    if image_url_obj is None and isinstance(part, dict):
        image_url_obj = part.get("input_image")
    if isinstance(image_url_obj, str):
        return image_url_obj
    if isinstance(image_url_obj, dict):
        return image_url_obj.get("url")
    if image_url_obj is not None:
        return getattr(image_url_obj, "url", None)
    return None


def _extract_audio_url_str(part: Any) -> str | None:
    audio_url_obj = _part_field(part, "audio_url")
    if isinstance(audio_url_obj, str):
        return audio_url_obj
    if isinstance(audio_url_obj, dict):
        return audio_url_obj.get("url")
    if audio_url_obj is not None:
        return getattr(audio_url_obj, "url", None)
    return None


def has_unextracted_media_parts(messages: Any) -> bool:
    """Iteratively check ``content``, ``content_blocks``, and nested ``tool_result`` lists for media."""
    if not messages:
        return False
    stack: list[Any] = []
    for msg in messages:
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, list):
                stack.extend(content)
            blocks = msg.get("content_blocks")
            if isinstance(blocks, list):
                stack.extend(blocks)
        else:
            content = getattr(msg, "content", None)
            if isinstance(content, list):
                stack.extend(content)
            blocks = getattr(msg, "content_blocks", None)
            if isinstance(blocks, list):
                stack.extend(blocks)
    while stack:
        part = stack.pop()
        part_type = _part_type_of(part)
        if part_type in _MEDIA_PART_TYPES:
            return True
        if part_type == "tool_result":
            nested = _part_field(part, "content")
            if isinstance(nested, list):
                stack.extend(nested)
    return False


def _extract_media(
    messages: list[dict[str, Any]],
    videos: list[str] | None,
) -> tuple[list[dict[str, Any]], list[Image.Image], list]:
    """
    Extract images and audio from OpenAI-format messages.

    Processes messages containing ``content`` or ``content_blocks`` arrays
    (including nested ``tool_result`` content lists) with image/audio/video
    parts, loads the media, rejects empty/malformed media parts instead of
    silently dropping them, and returns cleaned text-only messages alongside
    the loaded images and audio files.
    """
    text_messages = []
    images = []
    audio = []
    pending_images = []
    with _image_decode_cache_lock:
        generation = _image_decode_cache_generation

    def _consume_parts(parts: list[Any]) -> tuple[list[str], list[Any]]:
        text_parts: list[str] = []
        cleaned_parts: list[Any] = []
        for part in parts:
            part_type = _part_type_of(part)

            if part_type == "text":
                text = _part_field(part, "text")
                if text:
                    text_parts.append(text)
                cleaned_parts.append(part)

            elif part_type == "tool_result":
                nested = _part_field(part, "content")
                if isinstance(nested, list):
                    nested_texts, nested_clean = _consume_parts(nested)
                    if isinstance(part, dict):
                        new_part = dict(part)
                        new_part["content"] = nested_clean
                        cleaned_parts.append(new_part)
                    else:
                        cleaned_parts.append(part)
                    text_parts.extend(nested_texts)
                else:
                    cleaned_parts.append(part)

            elif part_type == "image":
                image = _part_field(part, "image")
                if isinstance(image, Image.Image):
                    images.append(image.convert("RGB"))
                    continue
                # Support url/data fallback; reject invalid non-PIL image dicts loudly.
                url = _part_field(part, "url") or _part_field(part, "data")
                if isinstance(url, str) and url:
                    img_bytes = _decode_base64_data_uri(url, field="image")
                    key = hashlib.sha256(img_bytes).hexdigest()
                    hit = _cached_image(key)
                    if hit is None:
                        pending_images.append((len(images), img_bytes))
                    images.append(hit)
                    continue
                raise InvalidRequestError(
                    "Image content part must contain a valid PIL image or data URI.",
                    field="messages",
                )

            elif part_type in ("image_url", "input_image"):
                url = _extract_image_url_str(part)
                if not url:
                    raise InvalidRequestError(
                        "Image content part is missing a non-empty image_url.",
                        field="image_url",
                    )
                img_bytes = _decode_base64_data_uri(url, field="image_url")
                key = hashlib.sha256(img_bytes).hexdigest()
                hit = _cached_image(key)
                if hit is None:
                    pending_images.append((len(images), img_bytes))
                images.append(hit)

            elif part_type == "input_audio":
                input_audio = _part_field(part, "input_audio")
                if not input_audio or not isinstance(input_audio, dict):
                    raise InvalidRequestError(
                        "Audio content part is missing input_audio data.",
                        field="input_audio",
                    )
                data = input_audio.get("data", "")
                if isinstance(data, str):
                    if not data:
                        raise InvalidRequestError(
                            "Audio content part is missing input_audio.data.",
                            field="input_audio",
                        )
                    audio.append(io.BytesIO(_decode_input_audio_data(data)))
                elif isinstance(data, bytes):
                    audio.append(io.BytesIO(data))
                else:
                    audio.append(data)

            elif part_type == "audio_url":
                url = _extract_audio_url_str(part)
                if not url:
                    raise InvalidRequestError(
                        "Audio content part is missing audio_url.",
                        field="audio_url",
                    )
                audio.append(io.BytesIO(_decode_input_audio_data(url)))

            elif part_type in ("video", "video_url", "input_video"):
                if videos is None:
                    raise InvalidRequestError(
                        "Video input is not supported by oMLX.",
                        field="messages",
                    )
                url = _video_url(part)
                if not url:
                    raise InvalidRequestError(
                        "Video content part is missing video_url.",
                        field="messages",
                    )
                videos.append(url)
            else:
                cleaned_parts.append(part)
        return text_parts, cleaned_parts

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        content_blocks = msg.get("content_blocks")

        has_content_list = isinstance(content, list)
        has_blocks_list = isinstance(content_blocks, list)
        if not has_content_list and not has_blocks_list:
            text_messages.append({"role": role, "content": content or ""})
            for key in msg:
                if key not in ("role", "content"):
                    text_messages[-1][key] = msg[key]
            continue

        text_parts: list[str] = []
        if has_content_list:
            c_texts, _ = _consume_parts(content)
            text_parts.extend(c_texts)
            new_content = "\n".join(text_parts) if text_parts else ""
        else:
            new_content = content or ""

        new_msg: dict[str, Any] = {"role": role, "content": new_content}
        for key in msg:
            if key in ("role", "content"):
                continue
            if key == "content_blocks" and isinstance(content_blocks, list) and has_blocks_list:
                _, cleaned_blocks = _consume_parts(content_blocks)
                new_msg["content_blocks"] = cleaned_blocks
            else:
                new_msg[key] = msg[key]
        text_messages.append(new_msg)

    # Retain every existing hit before inserting misses. A long chronological
    # history can exceed the cache; decoding its oldest misses first would
    # otherwise evict later hits before this request reaches them.
    for index, img_bytes in pending_images:
        images[index] = _load_image_bytes(
            img_bytes, field="image_url", generation=generation
        )

    return text_messages, images, audio


def vision_config_hash(
    config: Any,
    *,
    pad_color: tuple[int, int, int] = (127, 127, 127),
    vision_norm_eps: float = 1e-6,
) -> str:
    """Compute a deterministic hash of vision preprocessing & tower geometry.

    Includes patch size, downsample ratio, max token budget, min pixels,
    max aspect ratio, pad color, and RMSNorm epsilon so changing any vision
    preprocessing parameter rotates cached vision feature keys cleanly.
    """
    def _get_val(key: str, default: Any = None) -> Any:
        if isinstance(config, dict):
            return config.get(key, default)
        return getattr(config, key, default)

    raw_rope_theta = _get_val("vision_rope_theta", 10000.0)
    raw_norm_eps = _get_val("vision_norm_eps", vision_norm_eps)
    payload = {
        "dim": _get_val("dim", None),
        "vision_n_layers": _get_val("vision_n_layers", None),
        "vision_dim": _get_val("vision_dim", 1024),
        "vision_n_heads": _get_val("vision_n_heads", 16),
        "vision_inter_dim": _get_val("vision_inter_dim", 2816),
        "vision_rope_theta": float(10000.0 if raw_rope_theta is None else raw_rope_theta),
        "vision_patch_size": _get_val("vision_patch_size", 14),
        "vision_downsample_ratio": _get_val("vision_downsample_ratio", 3),
        "vision_max_n_token": _get_val("vision_max_n_token", 1024),
        "vision_min_pixels": _get_val("vision_min_pixels", 544 * 544),
        "vision_max_wh_ratio": _get_val("vision_max_wh_ratio", None),
        "pad_color": list(pad_color),
        "vision_norm_eps": float(vision_norm_eps if raw_norm_eps is None else raw_norm_eps),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def compute_image_hash(
    images: list[Image.Image],
    *,
    vision_config: Any = None,
) -> str | None:
    """
    Compute a SHA256 hash from a list of images for prefix cache deduplication.

    Uses image size and raw pixel data to produce a deterministic hash.
    When ``vision_config`` is supplied, folds ``vision_config_hash`` into the
    digest so preprocessing/geometry changes rotate cache keys automatically.
    Returns None if images list is empty.

    Args:
        images: List of PIL Image objects
        vision_config: Optional vision configuration object or dict

    Returns:
        Hex-encoded SHA256 hash string, or None if no images
    """
    if not images:
        return None

    hasher = hashlib.sha256()
    if vision_config is not None:
        hasher.update(f"vcfg:{vision_config_hash(vision_config)}:".encode())
    for img in images:
        # Include image dimensions
        hasher.update(f"{img.size[0]}x{img.size[1]}".encode())
        # Include raw pixel data (convert to RGB for consistency)
        rgb_img = img.convert("RGB")
        hasher.update(rgb_img.tobytes())

    return hasher.hexdigest()


def compute_per_image_hashes(
    images: list[Image.Image],
    *,
    vision_config: Any = None,
) -> list[str]:
    """Compute individual SHA256 hashes for each image.

    When ``vision_config`` is supplied, folds ``vision_config_hash`` into each
    per-image digest. Returns a list of hex-encoded hash strings, one per image.
    """
    cfg_prefix = (
        f"vcfg:{vision_config_hash(vision_config)}:".encode()
        if vision_config is not None
        else None
    )
    hashes = []
    for img in images:
        hasher = hashlib.sha256()
        if cfg_prefix is not None:
            hasher.update(cfg_prefix)
        hasher.update(f"{img.size[0]}x{img.size[1]}".encode())
        rgb_img = img.convert("RGB")
        hasher.update(rgb_img.tobytes())
        hashes.append(hasher.hexdigest())
    return hashes


def image_hash_prefixes(
    images: list[Image.Image],
    *,
    vision_config: Any = None,
) -> list[str]:
    """``compute_image_hash(images[:k])`` for every k, in one pass."""
    cumulative = hashlib.sha256()
    if vision_config is not None:
        cumulative.update(f"vcfg:{vision_config_hash(vision_config)}:".encode())
    prefixes: list[str] = []
    for img in images:
        cumulative.update(f"{img.size[0]}x{img.size[1]}".encode())
        cumulative.update(img.convert("RGB").tobytes())
        prefixes.append(cumulative.copy().hexdigest())
    return prefixes
