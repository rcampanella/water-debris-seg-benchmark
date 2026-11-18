"""Expand environment variables such as ``${WATER_DEBRIS_SCRATCH_ROOT}`` in Detectron2 / fvcore YAML configs.

Detectron2 resolves ``_BASE_`` and ``MODEL.WEIGHTS`` literally, so configs that point into the scratch tree would
otherwise need a user-specific absolute path. Call :func:`enable_env_vars_in_configs` before ``merge_from_file``.
"""

from __future__ import annotations

import io
import os

from water_debris_seg.paths import scratch_root


def enable_env_vars_in_configs() -> None:
    os.environ.setdefault("WATER_DEBRIS_SCRATCH_ROOT", str(scratch_root()))
    from fvcore.common.config import CfgNode

    if getattr(CfgNode, "_wds_expand_env", False):
        return
    orig = CfgNode._open_cfg.__func__

    def _open_cfg(cls, filename):
        with orig(cls, filename) as f:
            text = f.read()
        if isinstance(text, bytes):
            text = text.decode()
        return io.StringIO(os.path.expandvars(text))

    CfgNode._open_cfg = classmethod(_open_cfg)
    CfgNode._wds_expand_env = True
