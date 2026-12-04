"""Dump the AivisSpeech Engine's synthesis inputs (the parity reference for our frontend).

Runs the Engine's own code path, the way its HTTP API does it: UserDictionary() at startup (default dictionaries
+ the example user entry), /audio_query (create_accent_phrases + AudioQuery with kana=text), /synthesis
(synthesize_wave). ONNX CPU. Records, per sentence, what reaches the two ONNX sessions (JP-BERT input_ids /
attention_mask; the synthesis session's 11 inputs and its raw output) and the word2ph passed to the BERT feature
expansion, plus the Engine's final wave.

Deterministic synthesis for the end-to-end reference: tempoDynamicsScale=0 (sdp_ratio 0), noise = noise_w = 0.
The frontend tensors do not depend on these.

Run with the Engine venv, from the Engine checkout (see text_service/README.md):
  cd <AivisSpeech-Engine> && <engine-venv>/bin/python <text_service>/tools/dump_engine_inputs.py \
      --aivmx <voice>.aivmx --sentences <text_service>/tests/data/parity_sentences.json --out <dir>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile

sys.path.insert(0, str(Path.cwd()))

ap = argparse.ArgumentParser()
ap.add_argument("--aivmx", type=Path, required=True)
ap.add_argument("--sentences", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--bert-cache", type=Path, required=True)
ap.add_argument("--style", default="ノーマル", help="style name used for the sentence set")
ap.add_argument("--style-sentence", default="テストです。", help="sentence synthesized once per style (style vecs)")
ap.add_argument("--only", nargs="*", help="labels to dump (default: all)")
args = ap.parse_args()

import style_bert_vits2.models.infer_onnx as infer_onnx_mod  # noqa: E402
from voicevox_engine.aivm_manager import AivmManager  # noqa: E402
from voicevox_engine.metas.metas import StyleId  # noqa: E402
from voicevox_engine.model import AudioQuery  # noqa: E402
from voicevox_engine.tts_pipeline.style_bert_vits2_tts_engine import StyleBertVITS2TTSEngine  # noqa: E402
from voicevox_engine.user_dict.user_dict_manager import UserDictionary  # noqa: E402
from voicevox_engine.utility.aivishub_client import AivisHubClient  # noqa: E402

# --- instrumentation ---------------------------------------------------------------------------------------------
calls: list[dict[str, Any]] = []
bert_feature_calls: list[dict[str, Any]] = []
_orig_io_binding = ort.InferenceSession.io_binding
_orig_run_iob = ort.InferenceSession.run_with_iobinding


class RecordingBinding:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.inputs: dict[str, np.ndarray] = {}

    def bind_ortvalue_input(self, name: str, value: Any) -> Any:
        self.inputs[name] = value.numpy().copy()
        return self._inner.bind_ortvalue_input(name, value)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


def io_binding(self: ort.InferenceSession) -> RecordingBinding:
    return RecordingBinding(_orig_io_binding(self))


def run_with_iobinding(self: ort.InferenceSession, iobinding: Any, run_options: Any = None) -> Any:
    inner = iobinding._inner if isinstance(iobinding, RecordingBinding) else iobinding
    r = _orig_run_iob(self, inner, run_options)
    if isinstance(iobinding, RecordingBinding):
        names = [i.name for i in self.get_inputs()]
        kind = "bert" if "input_ids" in names else "synth"
        calls.append({"kind": kind, "inputs": iobinding.inputs, "output": inner.get_outputs()[0].numpy().copy()})
    return r


ort.InferenceSession.io_binding = io_binding  # type: ignore[method-assign]
ort.InferenceSession.run_with_iobinding = run_with_iobinding  # type: ignore[method-assign]

_orig_extract = infer_onnx_mod.extract_bert_feature_onnx


def extract_bert_feature_onnx(text: str, word2ph: list[int], *a: Any, **kw: Any) -> Any:
    bert_feature_calls.append({"norm_text": text, "word2ph": list(word2ph), "sep_text": list(kw.get("sep_text") or [])})
    return _orig_extract(text, word2ph, *a, **kw)


infer_onnx_mod.extract_bert_feature_onnx = extract_bert_feature_onnx

_orig_infer_onnx = infer_onnx_mod.infer_onnx


def infer_onnx_deterministic(*a: Any, **kw: Any) -> Any:
    kw["noise_scale"] = 0.0
    kw["noise_scale_w"] = 0.0
    return _orig_infer_onnx(*a, **kw)


infer_onnx_mod.infer_onnx = infer_onnx_deterministic


class NoNetworkAivisHubClient(AivisHubClient):
    def fetch_default_models(self) -> list[Any]:
        return []

    def fetch_forced_removal_rules(self) -> list[Any]:
        return []


def audio_query(engine: StyleBertVITS2TTSEngine, text: str, style_id: StyleId) -> AudioQuery:
    # same fields as the Engine's /audio_query, except tempoDynamicsScale=0 (deterministic reference)
    return AudioQuery(
        accent_phrases=engine.create_accent_phrases(text, style_id, True),
        speedScale=1.0,
        intonationScale=1.0,
        tempoDynamicsScale=0.0,
        pitchScale=0.0,
        volumeScale=1.0,
        prePhonemeLength=0.1,
        postPhonemeLength=0.1,
        pauseLength=None,
        pauseLengthScale=1,
        outputSamplingRate=engine.default_sampling_rate,
        outputStereo=False,
        kana=text,
    )


def run_one(engine: StyleBertVITS2TTSEngine, text: str, style_id: StyleId) -> dict[str, np.ndarray]:
    calls.clear()
    bert_feature_calls.clear()
    query = audio_query(engine, text, style_id)
    wave = engine.synthesize_wave(query, style_id, enable_interrogative_upspeak=True)
    bert = [c for c in calls if c["kind"] == "bert"]
    synth = [c for c in calls if c["kind"] == "synth"]
    assert len(bert) == 1 and len(synth) == 1 and len(bert_feature_calls) == 1, [c["kind"] for c in calls]
    feeds = synth[0]["inputs"]
    rec: dict[str, np.ndarray] = {
        "phonemes": feeds["x_tst"][0].astype(np.int64),
        "tones": feeds["tones"][0].astype(np.int64),
        "languages": feeds["language"][0].astype(np.int64),
        "word2ph": np.array(bert_feature_calls[0]["word2ph"], dtype=np.int64),
        "bert_input_ids": bert[0]["inputs"]["input_ids"][0].astype(np.int64),
        "bert_attention_mask": bert[0]["inputs"]["attention_mask"][0].astype(np.int64),
        "bert_hidden": bert[0]["output"],  # [T_tok, 1024] ONNX CPU JP-BERT output (the Engine's fp16 model)
        "style_vec": feeds["style_vec"][0],
        "sid": feeds["sid"].astype(np.int64),
        "length_scale": feeds["length_scale"],
        "sdp_ratio": feeds["sdp_ratio"],
        "noise_scale": feeds["noise_scale"],
        "noise_scale_w": feeds["noise_scale_w"],
        "x_tst_lengths": feeds["x_tst_lengths"],
        "audio_raw": synth[0]["output"].reshape(-1),
        "wave": np.asarray(wave, dtype=np.float32),
        "bert_text": np.array(bert_feature_calls[0]["norm_text"]),
        "sep_text": np.array(bert_feature_calls[0]["sep_text"]),
        "accent_phrases": np.array(json.dumps([ap.model_dump() for ap in query.accent_phrases], ensure_ascii=False)),
    }
    return rec


def main() -> None:
    sentences: dict[str, str] = json.loads(args.sentences.read_text(encoding="utf-8"))
    if args.only:
        sentences = {k: sentences[k] for k in args.only}
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="text-service-dump-") as tmp_s:
        tmp = Path(tmp_s)
        # Engine startup order (run.py): UserDictionary() applies the default dictionaries to pyopenjtalk
        UserDictionary(user_dict_path=tmp / "user_dict.json")
        models_dir = tmp / "Models"
        models_dir.mkdir()
        shutil.copyfile(args.aivmx, models_dir / args.aivmx.name)
        mgr = AivmManager(
            models_dir,
            aivishub_client=NoNetworkAivisHubClient(installation_uuid_path=tmp / "installation_uuid.dat"),
            cache_file_path=tmp / "aivm_infos_cache.json",
            is_background_scan_enabled=False,
        )
        engine = StyleBertVITS2TTSEngine(mgr, use_gpu=False, load_all_models=False, bert_model_cache_dir=args.bert_cache)
        styles: dict[str, int] = {}
        for sp in mgr.get_speakers():
            for st in sp.styles:
                styles[st.name] = int(st.id)
        print(json.dumps({"styles": styles}, ensure_ascii=False), flush=True)
        style_id = StyleId(styles[args.style])
        summary = []
        for label, text in sentences.items():
            rec = run_one(engine, text, style_id)
            np.savez(args.out / f"{label}.npz", text=np.array(text), style_name=np.array(args.style), **rec)
            soundfile.write(args.out / f"{label}_engine.wav", rec["wave"], 44100, subtype="PCM_16")
            info = {
                "label": label,
                "text": text,
                "bert_tokens": int(rec["bert_input_ids"].size),
                "phonemes": int(rec["phonemes"].size),
                "raw_samples": int(rec["audio_raw"].size),
                "frames": int(rec["audio_raw"].size) // 512,
            }
            print(json.dumps(info, ensure_ascii=False), flush=True)
            summary.append(info)
        # one sentence per style: style vectors as the Engine builds them
        for name, sid in styles.items():
            rec = run_one(engine, args.style_sentence, StyleId(sid))
            np.savez(args.out / f"style__{name}.npz", text=np.array(args.style_sentence), style_name=np.array(name),
                     **{k: v for k, v in rec.items() if k not in ("audio_raw", "wave")})
        (args.out / "summary.json").write_text(json.dumps({"styles": styles, "sentences": summary}, ensure_ascii=False,
                                                          indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
