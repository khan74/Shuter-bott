"""
TorchAudio 2.9+ routes load() through torchcodec native DLLs; on Windows those often fail
(libtorchcodec / FFmpeg DLL chain). Coqui XTTS uses torchaudio.load() for speaker WAV.

Import this module once before `from TTS...` so torchaudio.load uses soundfile instead.
"""
from __future__ import annotations

import os


def apply_patch() -> None:
    import torch
    import torchaudio
    import soundfile as sf

    def load(
        uri,
        frame_offset: int = 0,
        num_frames: int = -1,
        normalize: bool = True,
        channels_first: bool = True,
        format=None,
        buffer_size: int = 4096,
        backend=None,
    ):
        if not isinstance(uri, (str, bytes, os.PathLike)):
            raise TypeError("soundfile fallback only supports path-like URIs")
        path = os.fsdecode(uri)
        data, sr = sf.read(path, always_2d=True, dtype="float32")
        if frame_offset:
            data = data[frame_offset:]
        if num_frames >= 0:
            data = data[:num_frames]
        if channels_first:
            audio = torch.from_numpy(data.T.copy())
        else:
            audio = torch.from_numpy(data.copy())
        return audio, sr

    torchaudio.load = load  # type: ignore[method-assign]


apply_patch()
