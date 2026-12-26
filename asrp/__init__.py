"""Text utilities are available without importing any speech models."""
from importlib import import_module as _import_module

from .metric import cer, chunked_cer, chunked_wer, wer
from .preprocessing import *

_SPEECH_EXPORTS = {
    "Code2Speech": "code2voice",
    "HFSpeechInference": "interface",
    "HFWhisperInference": "interface",
    "WhisperInference": "interface",
    "LiveSpeech": "live",
    "live_asr_process": "live",
    "live_vad_process": "live",
    "live_list_microphones": "live",
    "live_get_input_device_id": "live",
    "Seeak": "seeak",
    "extract_d_vector": "speaker_embedding",
    "extract_x_vector": "speaker_embedding",
    "SpeechEnhancer": "speech_enhancement",
    "HubertCode": "voice2code",
}
__all__ = ["cer", "wer", "chunked_wer", "chunked_cer", "langs", *_SPEECH_EXPORTS]
__all__ += [key for key in globals() if key.startswith("fun_")]


def __getattr__(name):
    if name in _SPEECH_EXPORTS:
        value = getattr(_import_module("." + _SPEECH_EXPORTS[name], __name__), name)
    elif name in _SPEECH_EXPORTS.values() or name == "voice2code_model":
        value = _import_module("." + name, __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
