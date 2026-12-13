from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.adapters.registry import get_adapter, list_available_models
from benchmark.metrics.intelligibility import (
    compute_cer,
    compute_entity_cer,
    compute_wer,
    detect_hallucination,
    run_asr_transcription,
)
from benchmark.metrics.streaming_perf import measure_streaming_run, percentile
from benchmark.metrics.voice_quality import (
    compute_dnsmos,
    compute_prosody_and_emphasis,
    compute_speaker_similarity,
    compute_voice_diversity,
    downsample_to_8khz_telephony,
    extract_speaker_embedding,
)


def load_dataset(dataset_path: Path, subsets: list[str] | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if subsets and row.get("subset") not in subsets:
                continue
            items.append(row)
    return items


def _safe_mean(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def evaluate_model(
    model_name: str,
    dataset: list[dict[str, Any]],
    threads: int,
    telephony_8k: bool,
    dry_run: bool,
) -> dict[str, Any]:
    adapter = get_adapter(model_name)
    adapter.configure_cpu_threads(threads)

    voice_state_cache: dict[str, Any] = {}
    embeddings_by_speaker: dict[str, list[list[float]]] = {}

    cer_list: list[float] = []
    wer_list: list[float] = []
    entity_cer_list: list[float] = []
    halluc_flags: list[bool] = []
    sim_list: list[float] = []
    prosody_list: list[float] = []
    emph_list: list[float] = []
    dnsmos_list: list[float] = []
    ttfa_cold_list: list[float] = []
    ttfa_warm_list: list[float] = []
    rtf_list: list[float] = []
    underrun_list: list[float] = []
    ram_list: list[float] = []
    sample_logs: list[dict[str, Any]] = []

    skipped = 0
    for item in dataset:
        lang = item.get("lang", "vi")
        if lang == "vi" and not adapter.supports_vi:
            skipped += 1
            continue
        if lang == "vi-en" and (not adapter.supports_vi or not adapter.supports_en):
            skipped += 1
            continue
        if lang == "en" and not adapter.supports_en:
            skipped += 1
            continue

        speaker_id = item.get("speaker_id") or "default"
        ref_audio = item.get("ref_audio")
        cache_key = f"{speaker_id}:{ref_audio}"

        synth_res, stream_metrics, voice_state = measure_streaming_run(
            adapter=adapter,
            text=item["text"],
            ref_audio_path=ref_audio,
            lang=lang,
            speaker_id=speaker_id,
            cached_voice_state=voice_state_cache.get(cache_key),
        )
        voice_state_cache[cache_key] = voice_state

        eval_pcm = synth_res.pcm
        eval_sr = synth_res.sample_rate
        if telephony_8k:
            eval_pcm, eval_sr = downsample_to_8khz_telephony(eval_pcm, eval_sr)

        hyp_text = run_asr_transcription(
            pcm=eval_pcm,
            sample_rate=eval_sr,
            ref_text=item["text"],
            model_name=model_name,
            entities=item.get("entities") or [],
            lang=lang,
            dry_run=dry_run,
        )

        cer = compute_cer(item["text"], hyp_text)
        wer = compute_wer(item["text"], hyp_text)
        ent_cer = compute_entity_cer(item.get("entities") or [], hyp_text)
        is_halluc, halluc_reasons = detect_hallucination(
            ref_text=item["text"],
            hyp_text=hyp_text,
            audio_duration_s=synth_res.duration_s,
        )

        emb = extract_speaker_embedding(
            pcm=eval_pcm,
            sample_rate=eval_sr,
            speaker_id=speaker_id,
            model_name=model_name,
            dry_run=dry_run,
        )
        embeddings_by_speaker.setdefault(speaker_id, []).append(emb)
        sim = compute_speaker_similarity(
            gen_embedding=emb,
            ref_embedding=None,
            speaker_id=speaker_id,
            dry_run=dry_run,
        )

        dnsmos = compute_dnsmos(eval_pcm, eval_sr, model_name=model_name, dry_run=dry_run)
        pe = compute_prosody_and_emphasis(
            eval_pcm,
            eval_sr,
            expected_emphasis=item.get("expected_emphasis"),
            model_name=model_name,
            dry_run=dry_run,
        )

        cer_list.append(cer)
        wer_list.append(wer)
        if ent_cer is not None:
            entity_cer_list.append(ent_cer)
        halluc_flags.append(is_halluc)
        sim_list.append(sim)
        prosody_list.append(pe["prosody"])
        emph_list.append(pe["emphasis"])
        dnsmos_list.append(dnsmos["ovrl"])
        ttfa_cold_list.append(stream_metrics.ttfa_cold_ms)
        ttfa_warm_list.append(stream_metrics.ttfa_warm_ms)
        rtf_list.append(stream_metrics.rtf)
        underrun_list.append(stream_metrics.underrun_rate)
        ram_list.append(stream_metrics.peak_ram_mb)

        sample_logs.append(
            {
                "id": item["id"],
                "subset": item.get("subset"),
                "lang": lang,
                "cer": round(cer * 100.0, 2),
                "entity_cer": round(ent_cer * 100.0, 2) if ent_cer is not None else None,
                "hallucination": is_halluc,
                "halluc_reasons": halluc_reasons,
                "sim": round(sim, 3),
                "dnsmos_ovrl": round(dnsmos["ovrl"], 3),
                "ttfa_cold_ms": round(stream_metrics.ttfa_cold_ms, 1),
                "ttfa_warm_ms": round(stream_metrics.ttfa_warm_ms, 1),
                "rtf": round(stream_metrics.rtf, 3),
                "underrun_pct": round(stream_metrics.underrun_rate, 1),
            }
        )

    diversity = compute_voice_diversity(embeddings_by_speaker)
    halluc_pct = (sum(1 for f in halluc_flags if f) / float(len(halluc_flags)) * 100.0) if halluc_flags else 0.0

    summary = {
        "model": adapter.name,
        "params_m": adapter.params_m,
        "evaluated_samples": len(cer_list),
        "skipped_samples": skipped,
        "cer_pct": round(_safe_mean(cer_list) * 100.0, 2),
        "wer_pct": round(_safe_mean(wer_list) * 100.0, 2),
        "entity_cer_pct": round(_safe_mean(entity_cer_list) * 100.0, 2) if entity_cer_list else 0.0,
        "halluc_pct": round(halluc_pct, 2),
        "sim": round(_safe_mean(sim_list), 3),
        "diversity": round(diversity, 3),
        "prosody": round(_safe_mean(prosody_list), 3),
        "emph": round(_safe_mean(emph_list), 3),
        "dnsmos": round(_safe_mean(dnsmos_list), 2),
        "ttfa_cold_p50_ms": round(percentile(ttfa_cold_list, 50.0), 1),
        "ttfa_cold_p95_ms": round(percentile(ttfa_cold_list, 95.0), 1),
        "ttfa_warm_p50_ms": round(percentile(ttfa_warm_list, 50.0), 1),
        "ttfa_warm_p95_ms": round(percentile(ttfa_warm_list, 95.0), 1),
        "ttfa_warm_p99_ms": round(percentile(ttfa_warm_list, 99.0), 1),
        "rtf": round(_safe_mean(rtf_list), 3),
        "underrun_pct": round(_safe_mean(underrun_list), 1),
        "peak_ram_mb": round(max(ram_list) if ram_list else 0.0, 1),
        "samples": sample_logs,
    }
    return summary


def format_markdown_report(
    summaries: list[dict[str, Any]],
    threads: int,
    telephony_8k: bool,
    dry_run: bool,
    dataset_path: Path,
) -> str:
    lines = [
        "# CPU Streaming TTS Benchmark Report (VI + EN)",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Dataset:** `{dataset_path}`",
        f"- **CPU Threads:** `{threads}` | **Telephony 8kHz:** `{telephony_8k}` | **Dry-run:** `{dry_run}`",
        "",
        "| Model | Params | CER% | Entity-CER% | Halluc% | SIM | Diversity | Prosody | Emph | DNSMOS | TTFA-Warm P50/P95 (ms) | RTF | Underrun% | Peak RAM (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| {s['model']} | {s['params_m']:.1f}M | {s['cer_pct']:.2f}% | "
            f"{s['entity_cer_pct']:.2f}% | {s['halluc_pct']:.2f}% | {s['sim']:.3f} | "
            f"{s['diversity']:.3f} | {s['prosody']:.3f} | {s['emph']:.3f} | "
            f"{s['dnsmos']:.2f} | {s['ttfa_warm_p50_ms']:.1f} / {s['ttfa_warm_p95_ms']:.1f} | "
            f"{s['rtf']:.3f} | {s['underrun_pct']:.1f}% | {s['peak_ram_mb']:.1f} |"
        )
    lines.append("")
    lines.append("> **Ghi chú:**")
    lines.append("> - `Entity-CER%`: Tỷ lệ sai ký tự trên brandname, giá tiền, mã sản phẩm và từ code-switching VI–EN.")
    lines.append("> - `Halluc%`: Tỷ lệ câu bị lặp n-gram, nuốt chữ nặng, hoặc dừng sớm/chạy lố bất thường.")
    lines.append("> - `Diversity`: Khoảng cách cosine trung bình giữa các speaker centroid (càng cao càng tránh mode collapse).")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark VI+EN Streaming TTS models on CPU."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mock_omni_student_65m", "mock_omnivoice_600m"],
        help=f"Models to evaluate. Available: {', '.join(list_available_models())}",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("benchmark/dataset/sample_eval_set.jsonl"),
        help="Path to JSONL evaluation set.",
    )
    parser.add_argument(
        "--subset",
        nargs="*",
        default=None,
        help="Optional subset filters (e.g. vi_clean en_clean vi_en_codeswitch_sales unseen_speaker_vc).",
    )
    parser.add_argument("--threads", type=int, default=4, help="CPU thread limit.")
    parser.add_argument(
        "--telephony-8k",
        action="store_true",
        help="Apply 8kHz G.711 mu-law degradation before intelligibility/DNSMOS checks.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use deterministic mock ASR/SIM/DNSMOS simulation without external weights.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/latest"),
        help="Directory to write report.md and report.json.",
    )
    args = parser.parse_args()

    dataset = load_dataset(args.dataset, args.subset)
    if not dataset:
        raise SystemExit(f"No evaluation items loaded from {args.dataset}")

    summaries = [
        evaluate_model(
            model_name=m,
            dataset=dataset,
            threads=args.threads,
            telephony_8k=args.telephony_8k,
            dry_run=args.dry_run,
        )
        for m in args.models
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_md = format_markdown_report(
        summaries=summaries,
        threads=args.threads,
        telephony_8k=args.telephony_8k,
        dry_run=args.dry_run,
        dataset_path=args.dataset,
    )

    md_path = args.output_dir / "report.md"
    json_path = args.output_dir / "report.json"
    md_path.write_text(report_md, encoding="utf-8")
    json_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    print(report_md)
    print(f"Saved reports to: {md_path} and {json_path}")


if __name__ == "__main__":
    main()
