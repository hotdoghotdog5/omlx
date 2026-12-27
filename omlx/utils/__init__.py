# SPDX-License-Identifier: Apache-2.0
"""
Utility modules for oMLX.

UP7-P11 (RT2-D5-14/15): Lazy PEP 562 module-level exports so importing
lightweight utilities (e.g. macos_qos, warm_mmap_pool, proc_memory) never
triggers eager hardware / mlx / tokenizer imports!
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Tokenizer utilities
    "get_tokenizer_config": (".tokenizer", "get_tokenizer_config"),
    "apply_qwen3_fix": (".tokenizer", "apply_qwen3_fix"),
    # Formatting
    "format_bytes_util": (".formatting", "format_bytes"),
    # Hardware utilities
    "HardwareInfo": (".hardware", "HardwareInfo"),
    "detect_hardware": (".hardware", "detect_hardware"),
    "get_chip_name": (".hardware", "get_chip_name"),
    "get_total_memory_bytes": (".hardware", "get_total_memory_bytes"),
    "get_total_memory_gb": (".hardware", "get_total_memory_gb"),
    "get_max_working_set_bytes": (".hardware", "get_max_working_set_bytes"),
    "get_mlx_device_name": (".hardware", "get_mlx_device_name"),
    "is_mlx_available": (".hardware", "is_mlx_available"),
    "is_apple_silicon": (".hardware", "is_apple_silicon"),
    "get_mlx_version": (".hardware", "get_mlx_version"),
    "get_mlx_lm_version": (".hardware", "get_mlx_lm_version"),
    "get_mlx_vlm_version": (".hardware", "get_mlx_vlm_version"),
    "format_bytes": (".hardware", "format_bytes"),
    "DEFAULT_MEMORY_BYTES": (".hardware", "DEFAULT_MEMORY_BYTES"),
    # Install detection
    "get_cli_command_prefix": (".install", "get_cli_command_prefix"),
    "get_cli_prefix": (".install", "get_cli_prefix"),
    "get_install_method": (".install", "get_install_method"),
    "is_app_bundle": (".install", "is_app_bundle"),
    "is_homebrew": (".install", "is_homebrew"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    # Tokenizer utilities
    "get_tokenizer_config",
    "apply_qwen3_fix",
    # Hardware utilities
    "HardwareInfo",
    "detect_hardware",
    "get_chip_name",
    "get_total_memory_bytes",
    "get_total_memory_gb",
    "get_max_working_set_bytes",
    "get_mlx_device_name",
    "is_mlx_available",
    "is_apple_silicon",
    "get_mlx_version",
    "get_mlx_lm_version",
    "get_mlx_vlm_version",
    "format_bytes",
    "DEFAULT_MEMORY_BYTES",
    # Install detection
    "get_cli_command_prefix",
    "get_cli_prefix",
    "get_install_method",
    "is_app_bundle",
    "is_homebrew",
]
