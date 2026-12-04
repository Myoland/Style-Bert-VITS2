# Re-implements the AivisSpeech Engine's default-dictionary loading (AivisSpeech-Engine rev
# 38c52df1bab6231c147b024c22b9504f5aeeed21, voicevox_engine/user_dict/user_dict_manager.py).
# Copyright (c) the AivisSpeech Engine authors. Licensed under the GNU Lesser General Public License v3.0,
# see LGPL_LICENSE at the repository root.
"""OpenJTalk user dictionaries, applied the way the AivisSpeech Engine does at startup."""

from __future__ import annotations

import logging
from pathlib import Path

import pyopenjtalk

logger = logging.getLogger(__name__)


def apply_default_dictionaries(dict_dir: Path) -> list[Path]:
    """Load every *.dic under dict_dir (name order) into the process-wide OpenJTalk, as the Engine's
    UserDictionary.apply_jtalk_dictionary() does with resources/dictionaries."""
    paths = sorted(dict_dir.glob("**/*.dic"))
    if paths:
        pyopenjtalk.update_global_jtalk_with_user_dict([str(p.resolve(strict=True)) for p in paths])
    logger.info("OpenJTalk dictionaries: %d from %s", len(paths), dict_dir)
    return paths
