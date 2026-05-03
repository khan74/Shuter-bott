import torchaudio_soundfile_patch  # noqa: F401

import torch
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import XttsArgs, XttsAudioConfig
from TTS.config.shared_configs import BaseDatasetConfig

# Allowlist all required classes for XTTS v2
torch.serialization.add_safe_globals([
    XttsConfig,
    XttsAudioConfig,
    BaseDatasetConfig,
    XttsArgs,
])

from TTS.api import TTS

speaker_wav = "shuter voz base/shuter base para clon.wav"
text = "Hola, soy una voz clonada usando Coqui TTS, y estoy hablando en español."
output_path = "cloned_voice_es.wav"

model_name = "tts_models/multilingual/multi-dataset/xtts_v2"

print(f"🎤 Cargando modelo: {model_name}")
tts = TTS(model_name)

tts.tts_to_file(
    text=text,
    file_path=output_path,
    speaker_wav=speaker_wav,
    language="es"
)

print(f"✅ Audio generado y guardado como: {output_path}")