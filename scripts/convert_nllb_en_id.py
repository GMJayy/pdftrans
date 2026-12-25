#!/usr/bin/env python3
"""
Convert Ik45/nllb-en-id-finetuned (or any Hugging Face M2M100/NLLB Seq2Seq model)
into INT8 quantized ONNX files with zero-copy KV-cache compatible with `pdftrans`:
  - encoder_model_quantized.onnx
  - decoder_model_quantized.onnx
  - decoder_with_past_model_quantized.onnx
  - config.json
  - tokenizer.json
  - engine.toml (language token metadata for pdftrans custom engine)

Runs each export/quantize stage in an isolated subprocess so peak RAM stays low (<2.5 GB)
and intermediate FP32 ONNX files are deleted immediately after quantization.

Usage:
  python3 scripts/convert_nllb_en_id.py \
      --src Ik45/nllb-en-id-finetuned \
      --out ~/.pdftrans/models/nllb-en-id-finetuned
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_export_stage(stage: str, src: str, fp32_path: Path, src_lang: str, tgt_lang: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, input_ids, attention_mask):
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state

    class DecoderInitWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.decoder = model.model.decoder
            self.lm_head = model.lm_head
            self.num_layers = model.config.decoder_layers

        def forward(self, input_ids, encoder_attention_mask, encoder_hidden_states):
            out = self.decoder(
                input_ids=input_ids,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=True,
                return_dict=True,
            )
            logits = self.lm_head(out.last_hidden_state)
            pkv = out.past_key_values
            presents = []
            for i in range(self.num_layers):
                presents.extend([
                    pkv.self_attention_cache.layers[i].keys,
                    pkv.self_attention_cache.layers[i].values,
                    pkv.cross_attention_cache.layers[i].keys,
                    pkv.cross_attention_cache.layers[i].values,
                ])
            return (logits, *presents)

    class DecoderWithPastWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.decoder = model.model.decoder
            self.lm_head = model.lm_head
            self.num_layers = model.config.decoder_layers
            self.d_model = model.config.d_model

        def forward(self, input_ids, encoder_attention_mask, *past_flat):
            self_cache = DynamicCache()
            cross_cache = DynamicCache()
            for i in range(self.num_layers):
                base = i * 4
                self_cache.update(past_flat[base], past_flat[base + 1], i)
                cross_cache.update(past_flat[base + 2], past_flat[base + 3], i)
            pkv = EncoderDecoderCache(self_cache, cross_cache)
            for i in range(self.num_layers):
                pkv.is_updated[i] = True
            dummy_enc = torch.zeros(
                (input_ids.shape[0], 1, self.d_model),
                dtype=past_flat[0].dtype,
                device=input_ids.device,
            )
            out = self.decoder(
                input_ids=input_ids,
                encoder_hidden_states=dummy_enc,
                encoder_attention_mask=encoder_attention_mask,
                past_key_values=pkv,
                use_cache=True,
                return_dict=True,
            )
            logits = self.lm_head(out.last_hidden_state)
            new_pkv = out.past_key_values
            presents = []
            for i in range(self.num_layers):
                presents.extend([
                    new_pkv.self_attention_cache.layers[i].keys,
                    new_pkv.self_attention_cache.layers[i].values,
                ])
            return (logits, *presents)

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSeq2SeqLM.from_pretrained(src, attn_implementation="eager")
    model.eval()
    model.config.use_cache = True

    num_layers = model.config.decoder_layers
    src_lang_id = tok.convert_tokens_to_ids(src_lang)
    tgt_lang_id = tok.convert_tokens_to_ids(tgt_lang)
    if src_lang_id is None or src_lang_id == tok.unk_token_id:
        raise ValueError(f"Source language token '{src_lang}' not found in tokenizer")
    if tgt_lang_id is None or tgt_lang_id == tok.unk_token_id:
        raise ValueError(f"Target language token '{tgt_lang}' not found in tokenizer")

    enc_ids = torch.tensor([[src_lang_id, 18805, 1251, 2]], dtype=torch.long)
    enc_mask = torch.ones_like(enc_ids, dtype=torch.long)
    dec_init_ids = torch.tensor([[model.config.decoder_start_token_id, tgt_lang_id]], dtype=torch.long)

    if stage == "encoder":
        mod = EncoderWrapper(model.model.encoder).eval()
        args_tuple = (enc_ids, enc_mask)
        in_names = ["input_ids", "attention_mask"]
        out_names = ["last_hidden_state"]
        dyn = {
            "input_ids": {0: "batch", 1: "enc_seq"},
            "attention_mask": {0: "batch", 1: "enc_seq"},
            "last_hidden_state": {0: "batch", 1: "enc_seq"},
        }
    elif stage == "decoder_init":
        enc_wrap = EncoderWrapper(model.model.encoder).eval()
        with torch.no_grad():
            enc_hidden = enc_wrap(enc_ids, enc_mask)
        mod = DecoderInitWrapper(model).eval()
        args_tuple = (dec_init_ids, enc_mask, enc_hidden)
        in_names = ["input_ids", "encoder_attention_mask", "encoder_hidden_states"]
        out_names = ["logits"]
        dyn = {
            "input_ids": {0: "batch", 1: "dec_seq"},
            "encoder_attention_mask": {0: "batch", 1: "enc_seq"},
            "encoder_hidden_states": {0: "batch", 1: "enc_seq"},
            "logits": {0: "batch", 1: "dec_seq"},
        }
        for i in range(num_layers):
            for suffix, seq_name in [
                ("decoder.key", "dec_seq"),
                ("decoder.value", "dec_seq"),
                ("encoder.key", "enc_seq"),
                ("encoder.value", "enc_seq"),
            ]:
                name = f"present.{i}.{suffix}"
                out_names.append(name)
                dyn[name] = {0: "batch", 2: seq_name}
    elif stage == "decoder_with_past":
        enc_wrap = EncoderWrapper(model.model.encoder).eval()
        dec_init_wrap = DecoderInitWrapper(model).eval()
        with torch.no_grad():
            enc_hidden = enc_wrap(enc_ids, enc_mask)
            init_res = dec_init_wrap(dec_init_ids, enc_mask, enc_hidden)
        mod = DecoderWithPastWrapper(model).eval()
        dec_step_ids = torch.tensor([[1251]], dtype=torch.long)
        args_tuple = (dec_step_ids, enc_mask, *init_res[1:])
        in_names = ["input_ids", "encoder_attention_mask"]
        out_names = ["logits"]
        dyn = {
            "input_ids": {0: "batch", 1: "dec_seq"},
            "encoder_attention_mask": {0: "batch", 1: "enc_seq"},
            "logits": {0: "batch", 1: "dec_seq"},
        }
        for i in range(num_layers):
            for suffix, seq_name in [
                ("decoder.key", "past_dec_seq"),
                ("decoder.value", "past_dec_seq"),
                ("encoder.key", "enc_seq"),
                ("encoder.value", "enc_seq"),
            ]:
                pname = f"past_key_values.{i}.{suffix}"
                in_names.append(pname)
                dyn[pname] = {0: "batch", 2: seq_name}
            for suffix in ("decoder.key", "decoder.value"):
                oname = f"present.{i}.{suffix}"
                out_names.append(oname)
                dyn[oname] = {0: "batch", 2: "total_dec_seq"}
    else:
        raise ValueError(f"Unknown stage: {stage}")

    import gc, io, onnx
    from onnxruntime.quantization import QuantType, QuantizationMode
    from onnxruntime.quantization.onnx_quantizer import ONNXQuantizer
    from onnxruntime.quantization.quant_utils import update_opset_version

    buf = io.BytesIO()
    torch.onnx.export(
        mod,
        args_tuple,
        buf,
        input_names=in_names,
        output_names=out_names,
        dynamic_axes=dyn,
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )
    mb = buf.tell() / (1024 * 1024)
    print(f"[{stage}] Exported FP32 ONNX in-memory ({mb:.1f} MB) in {time.monotonic() - t0:.1f}s")
    # Free PyTorch model before ONNX quantization to keep peak RAM low
    del mod, model, args_tuple
    gc.collect()

    t1 = time.monotonic()
    proto = onnx.load_from_string(buf.getvalue())
    buf.close()
    del buf
    gc.collect()

    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    import onnxruntime.quantization.base_quantizer as _bq
    import onnxruntime.quantization.onnx_quantizer as _oq
    import onnxruntime.quantization.quant_utils as _qu
    _bq.save_and_reload_model_with_shape_infer = lambda m: m
    _oq.save_and_reload_model_with_shape_infer = lambda m: m
    _qu.save_and_reload_model_with_shape_infer = lambda m: m
    proto = update_opset_version(proto, QuantType.QUInt8)
    quantizer = ONNXQuantizer(
        proto,
        False,  # per_channel
        False,  # reduce_range
        QuantizationMode.IntegerOps,
        False,  # static
        QuantType.QUInt8,
        QuantType.QUInt8,
        None,
        [],
        [],
        ["MatMul", "Gemm", "Gather"],
        {"MatMulConstBOnly": True, "DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    quantizer.quantize_model()
    quantizer.model.save_model_to_file(str(fp32_path), False)
    del proto
    gc.collect()
    q_mb = fp32_path.stat().st_size / (1024 * 1024)
    print(f"[{stage}] Quantized INT8 ONNX -> {fp32_path.name} ({q_mb:.1f} MB) in {time.monotonic() - t1:.1f}s")


def run_verify_stage(src: str, out_dir: Path, src_lang: str, tgt_lang: str):
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(src)
    cfg = json.loads((out_dir / "config.json").read_text())
    num_layers = cfg["decoder_layers"]
    tgt_lang_id = tok.convert_tokens_to_ids(tgt_lang)

    enc_sess = ort.InferenceSession(str(out_dir / "encoder_model_quantized.onnx"), providers=["CPUExecutionProvider"])
    dec_init_sess = ort.InferenceSession(str(out_dir / "decoder_model_quantized.onnx"), providers=["CPUExecutionProvider"])
    dec_past_sess = ort.InferenceSession(str(out_dir / "decoder_with_past_model_quantized.onnx"), providers=["CPUExecutionProvider"])

    tok.src_lang = src_lang
    samples = [
        "When you type a URL into your browser, it sends an HTTP request to the web server.",
        "Cross-Site Scripting allows attackers to inject malicious JavaScript into web pages viewed by other users.",
    ]
    for s in samples:
        ids = tok(s)["input_ids"]
        enc_in = np.array([ids], dtype=np.int64)
        mask = np.ones_like(enc_in, dtype=np.int64)

        t0 = time.monotonic()
        enc_h = enc_sess.run(None, {"input_ids": enc_in, "attention_mask": mask})[0]
        dec_in = np.array([[cfg["decoder_start_token_id"], tgt_lang_id]], dtype=np.int64)
        init_out = dec_init_sess.run(None, {
            "input_ids": dec_in,
            "encoder_attention_mask": mask,
            "encoder_hidden_states": enc_h,
        })
        next_tok = int(np.argmax(init_out[0][0, -1]))
        generated = [next_tok]

        dec_k = [init_out[1 + i * 4] for i in range(num_layers)]
        dec_v = [init_out[1 + i * 4 + 1] for i in range(num_layers)]
        enc_k = [init_out[1 + i * 4 + 2] for i in range(num_layers)]
        enc_v = [init_out[1 + i * 4 + 3] for i in range(num_layers)]

        for _ in range(64):
            if next_tok == cfg["eos_token_id"]:
                break
            feeds = {
                "input_ids": np.array([[next_tok]], dtype=np.int64),
                "encoder_attention_mask": mask,
            }
            for i in range(num_layers):
                feeds[f"past_key_values.{i}.decoder.key"] = dec_k[i]
                feeds[f"past_key_values.{i}.decoder.value"] = dec_v[i]
                feeds[f"past_key_values.{i}.encoder.key"] = enc_k[i]
                feeds[f"past_key_values.{i}.encoder.value"] = enc_v[i]
            step_out = dec_past_sess.run(None, feeds)
            next_tok = int(np.argmax(step_out[0][0, -1]))
            if next_tok == cfg["eos_token_id"]:
                break
            generated.append(next_tok)
            for i in range(num_layers):
                dec_k[i] = step_out[1 + i * 2]
                dec_v[i] = step_out[1 + i * 2 + 1]

        dt = time.monotonic() - t0
        print(f"ONNX INT8 ({dt:.2f}s) EN: {s}")
        print(f"ONNX INT8 ({dt:.2f}s) ID: {tok.decode(generated, skip_special_tokens=True)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default="/tmp/nllb_onnx_tmp")
    ap.add_argument("--src-lang", default="eng_Latn")
    ap.add_argument("--tgt-lang", default="ind_Latn")
    ap.add_argument("--internal-mode", choices=["export", "verify"])
    ap.add_argument("--internal-stage")
    ap.add_argument("--internal-fp32")
    ap.add_argument("--internal-out")
    args = ap.parse_args()

    if args.internal_mode == "export":
        run_export_stage(args.internal_stage, args.src, Path(args.internal_fp32), args.src_lang, args.tgt_lang)
        return
    if args.internal_mode == "verify":
        run_verify_stage(args.src, Path(args.out), args.src_lang, args.tgt_lang)
        return

    out_dir = Path(args.out).expanduser().resolve()
    tmp_dir = Path(args.tmp).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    stages = [
        ("encoder", "encoder_model_quantized.onnx"),
        ("decoder_init", "decoder_model_quantized.onnx"),
        ("decoder_with_past", "decoder_with_past_model_quantized.onnx"),
    ]
    script = str(Path(__file__).resolve())

    for stage, out_name in stages:
        out_path = out_dir / out_name
        if out_path.exists() and out_path.stat().st_size > 1_000_000:
            print(f"[{stage}] Reusing existing {out_path.name} ({out_path.stat().st_size / (1024*1024):.1f} MB)")
            continue
        subprocess.run(
            [
                sys.executable, script,
                "--src", args.src, "--out", str(out_dir), "--tmp", str(tmp_dir),
                "--src-lang", args.src_lang, "--tgt-lang", args.tgt_lang,
                "--internal-mode", "export", "--internal-stage", stage,
                "--internal-fp32", str(out_path),
            ],
            check=True,
        )

    # Copy config & tokenizer and generate engine.toml
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src)
    src_lang_id = tok.convert_tokens_to_ids(args.src_lang)
    tgt_lang_id = tok.convert_tokens_to_ids(args.tgt_lang)

    src_path = Path(args.src)
    if src_path.is_dir():
        for fname in ("config.json", "tokenizer.json"):
            if (src_path / fname).exists():
                shutil.copy2(src_path / fname, out_dir / fname)
    else:
        tok.save_pretrained(str(out_dir))
        from transformers import AutoConfig
        AutoConfig.from_pretrained(args.src).save_pretrained(str(out_dir))

    if src_lang_id is None or src_lang_id == tok.unk_token_id:
        raise ValueError(f"Source language token '{args.src_lang}' not found in tokenizer")
    if tgt_lang_id is None or tgt_lang_id == tok.unk_token_id:
        raise ValueError(f"Target language token '{args.tgt_lang}' not found in tokenizer")
    (out_dir / "engine.toml").write_text(
        f"name = {json.dumps(out_dir.name)}\n"
        f"source_repo = {json.dumps(args.src)}\n"
        f"src_lang_token = {json.dumps(args.src_lang)}\n"
        f"tgt_lang_token = {json.dumps(args.tgt_lang)}\n"
        f"src_lang_token_id = {src_lang_id}\n"
        f"forced_bos_token_id = {tgt_lang_id}\n"
    )

    subprocess.run(
        [
            sys.executable, script,
            "--src", args.src, "--out", str(out_dir),
            "--src-lang", args.src_lang, "--tgt-lang", args.tgt_lang,
            "--internal-mode", "verify",
        ],
        check=True,
    )
    total_mb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / (1024 * 1024)
    print(f"\nALL DONE! Total INT8 ONNX model size in {out_dir}: {total_mb:.1f} MB")


if __name__ == "__main__":
    main()
