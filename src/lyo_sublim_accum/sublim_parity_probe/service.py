"""Five-mode batch parity verifier and O(N) streaming benchmark service."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from ..collapse_risk_gate.models import CollapseGateConfig
from ..collapse_risk_gate.service import CollapseRiskGateService
from ..condenser_shard_sum.service import CondenserShardSumService
from ..shelf_ramp_step.models import RampStepConfig
from ..shelf_ramp_step.service import ShelfRampStepService
from ..sublim_flux_align.models import FluxAlignSpec
from ..sublim_flux_align.service import SublimFluxAlignService
from ..vial_shelf_intake.models import IntakeWatermarkPolicy, VialShelfSample
from ..vial_shelf_intake.service import VialShelfIntakeService
from .models import (
    ModeExecutionOutcome,
    ParityProbeReport,
    StreamingBenchReport,
    SyntheticWorkloadSpec,
)


class SublimParityProbeService:
    """Verifies exact numerical parity across batching topologies and benchmarks memory."""

    def __init__(self) -> None:
        self._intake = VialShelfIntakeService()
        self._align = SublimFluxAlignService()
        self._shard_sum = CondenserShardSumService()
        self._risk_gate = CollapseRiskGateService()
        self._ramp_step = ShelfRampStepService()

    def generate_synthetic_samples(self, spec: SyntheticWorkloadSpec) -> list[VialShelfSample]:
        """Generate realistic multi-shelf lyophilization primary-drying frames."""
        rng = random.Random(spec.seed)
        zones = ("edge", "center", "rear")
        samples: list[VialShelfSample] = []

        for idx in range(spec.sample_count):
            event_ts = spec.watermark_ms + 15_000 if (spec.include_future and idx == spec.sample_count - 1) else spec.base_ts_ms + idx * 1000
            product_temp = -19.2 if (spec.include_collapse_outlier and idx == 5) else -27.5 + rng.uniform(-2.4, 2.2)
            sublim_flux = (
                spec.high_baseline_offset + 910.0
                if (spec.include_collapse_outlier and idx == 5)
                else spec.high_baseline_offset + 418.0 + rng.uniform(-42.0, 56.0)
            )
            samples.append(
                VialShelfSample(
                    sample_id=f"lyo-{spec.seed}-{idx:04d}",
                    chamber_id="LYO-01",
                    shelf_idx=idx % 8,
                    vial_zone=zones[idx % 3],
                    event_ts_ms=event_ts,
                    chamber_pa=17.5 + rng.uniform(-3.2, 4.1),
                    sublim_flux_gm2h=sublim_flux,
                    product_temp_c=product_temp,
                    shelf_inlet_c=-12.0 + rng.uniform(-1.5, 2.5),
                    condenser_temp_c=-64.0 + rng.uniform(-3.0, 2.0),
                    is_empty_shelf=spec.include_masked and (idx % 11 == 9),
                    is_test_vial=spec.include_masked and (idx % 13 == 10),
                    is_padding=False,
                    shard_id=spec.shard_ids[idx % len(spec.shard_ids)],
                    program_version=spec.program_version,
                )
            )
        return samples

    def _run_chunked_mode(
        self, mode_name: str, samples: Sequence[VialShelfSample], policy: IntakeWatermarkPolicy,
        align_spec: FluxAlignSpec, gate_cfg: CollapseGateConfig, ramp_cfg: RampStepConfig, chunk_size: int,
    ) -> ModeExecutionOutcome:
        ver = policy.program_version
        global_acc = self._shard_sum.create_state(program_version=ver, generation_id=1)
        ramp_state = self._ramp_step.create_state(program_version=ver, generation_id=1)
        total_isolated: set[str] = set()
        total_masked = 0

        for start in range(0, len(samples), chunk_size):
            intake_res = self._intake.ingest(samples[start : start + chunk_size], policy)
            aligned = self._align.align_batch(intake_res.records, align_spec)
            gate_dec = self._risk_gate.evaluate_batch(aligned.frames, gate_cfg)
            total_isolated.update(gate_dec.isolated_sample_ids)

            chunk_acc = self._shard_sum.create_state(program_version=ver, generation_id=1)
            self._shard_sum.apply_frames(chunk_acc, aligned.frames, isolated_sample_ids=gate_dec.isolated_sample_ids)
            self._ramp_step.accumulate_from_report(ramp_state, self._shard_sum.finalize_report(chunk_acc))
            global_acc = self._shard_sum.merge_states([global_acc, chunk_acc], program_version=ver, generation_id=1)
            total_masked += chunk_acc.masked_count

        rep = self._shard_sum.finalize_report(global_acc)
        step = self._ramp_step.finalize_step(ramp_state, ramp_cfg)
        return ModeExecutionOutcome(
            mode_name, rep.active_count, total_masked, len(total_isolated),
            rep.mean_flux, rep.mean_pressure, step.updated_weights,
            step.recommended_ramp_c_per_min, rep.digest_hex, step.weights_digest,
        )

    def _run_multi_shard_mode(
        self, samples: Sequence[VialShelfSample], policy: IntakeWatermarkPolicy,
        align_spec: FluxAlignSpec, gate_cfg: CollapseGateConfig, ramp_cfg: RampStepConfig,
    ) -> ModeExecutionOutcome:
        ver = policy.program_version
        intake_res = self._intake.ingest(samples, policy)
        partitions = self._intake.partition_by_shard(intake_res.records)
        shard_states, total_isolated = [], set()
        for shard_records in partitions.values():
            aligned = self._align.align_batch(shard_records, align_spec)
            gate_dec = self._risk_gate.evaluate_batch(aligned.frames, gate_cfg)
            total_isolated.update(gate_dec.isolated_sample_ids)
            st = self._shard_sum.create_state(program_version=ver, generation_id=1)
            self._shard_sum.apply_frames(st, aligned.frames, isolated_sample_ids=gate_dec.isolated_sample_ids)
            shard_states.append(st)

        rep = self._shard_sum.finalize_report(self._shard_sum.merge_states(shard_states, program_version=ver, generation_id=1))
        ramp_state = self._ramp_step.create_state(program_version=ver, generation_id=1)
        self._ramp_step.accumulate_from_report(ramp_state, rep)
        step = self._ramp_step.finalize_step(ramp_state, ramp_cfg)
        return ModeExecutionOutcome(
            "multi_shard", rep.active_count, rep.masked_count, len(total_isolated),
            rep.mean_flux, rep.mean_pressure, step.updated_weights,
            step.recommended_ramp_c_per_min, rep.digest_hex, step.weights_digest,
        )

    def verify_five_mode_parity(
        self, samples: Sequence[VialShelfSample], policy: IntakeWatermarkPolicy,
        align_spec: FluxAlignSpec, gate_cfg: CollapseGateConfig, ramp_cfg: RampStepConfig,
        micro_batch_size: int = 4, seed: int = 9912, tolerance: float = 1e-12,
    ) -> ParityProbeReport:
        """Compare single, micro-batch, full, shuffled, multi-shard, and padded runs."""
        full_out = self._run_chunked_mode("full_batch", samples, policy, align_spec, gate_cfg, ramp_cfg, max(1, len(samples)))
        single_out = self._run_chunked_mode("single_record", samples, policy, align_spec, gate_cfg, ramp_cfg, 1)
        micro_out = self._run_chunked_mode("micro_batch", samples, policy, align_spec, gate_cfg, ramp_cfg, max(1, micro_batch_size))

        shuffled = list(samples)
        random.Random(seed + 17).shuffle(shuffled)
        shuffled_out = self._run_chunked_mode("shuffled", shuffled, policy, align_spec, gate_cfg, ramp_cfg, max(1, len(shuffled)))
        shard_out = self._run_multi_shard_mode(samples, policy, align_spec, gate_cfg, ramp_cfg)
        padded = self._intake.pad_to_width(samples, len(samples) + 7, policy.watermark_ms)
        padded_out = self._run_chunked_mode("padded_masked", padded, policy, align_spec, gate_cfg, ramp_cfg, max(1, len(padded)))

        outcomes = (full_out, single_out, micro_out, shuffled_out, shard_out, padded_out)
        max_diff, digests_match = 0.0, True
        for out in outcomes[1:]:
            diffs = [
                abs(out.mean_flux - full_out.mean_flux),
                abs(out.mean_pressure - full_out.mean_pressure),
                abs(out.recommended_ramp_c_per_min - full_out.recommended_ramp_c_per_min),
                *(abs(a - b) for a, b in zip(out.updated_weights, full_out.updated_weights)),
            ]
            max_diff = max(max_diff, max(diffs))
            if out.reduction_digest != full_out.reduction_digest or out.weights_digest != full_out.weights_digest:
                digests_match = False

        return ParityProbeReport(
            seed, len(samples), micro_batch_size, max_diff, tolerance,
            digests_match, (max_diff <= tolerance and digests_match), outcomes,
        )

    def run_streaming_benchmark(self, total_items: int = 600, batches: int = 12, seed: int = 9912) -> StreamingBenchReport:
        """Measure O(N) streaming throughput, P95 latency, and peak tracemalloc footprint."""
        total_items = max(10, int(total_items))
        batches = max(1, min(int(batches), total_items))
        per_batch = max(1, total_items // batches)
        policy = IntakeWatermarkPolicy(watermark_ms=1_730_010_000_000, program_version="lyo-v1")
        align_spec, gate_cfg, ramp_cfg = FluxAlignSpec(), CollapseGateConfig(), RampStepConfig()

        global_acc = self._shard_sum.create_state(max_ledger_entries=0)
        ramp_state = self._ramp_step.create_state()
        batch_latencies_ms: list[float] = []

        tracemalloc.start()
        t_start = time.perf_counter()
        produced = 0
        for b_idx in range(batches):
            count = per_batch if b_idx < batches - 1 else max(1, total_items - produced)
            produced += count
            b_t0 = time.perf_counter()
            samples = self.generate_synthetic_samples(
                SyntheticWorkloadSpec(
                    sample_count=count, seed=seed + b_idx,
                    base_ts_ms=1_730_000_000_000 + b_idx * 100_000,
                    watermark_ms=1_730_010_000_000, include_future=False,
                )
            )
            intake_res = self._intake.ingest(samples, policy)
            aligned = self._align.align_batch(intake_res.records, align_spec)
            gate_dec = self._risk_gate.evaluate_batch(aligned.frames, gate_cfg)
            batch_acc = self._shard_sum.create_state(max_ledger_entries=0)
            self._shard_sum.apply_frames(batch_acc, aligned.frames, isolated_sample_ids=gate_dec.isolated_sample_ids, track_ledger=False)
            self._ramp_step.accumulate_from_report(ramp_state, self._shard_sum.finalize_report(batch_acc))
            self._ramp_step.finalize_step(ramp_state, ramp_cfg, gate_decision=gate_dec)
            global_acc = self._shard_sum.merge_states([global_acc, batch_acc])
            batch_latencies_ms.append((time.perf_counter() - b_t0) * 1000.0)

        elapsed = max(1e-9, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        batch_latencies_ms.sort()
        p95_idx = min(len(batch_latencies_ms) - 1, int(0.95 * len(batch_latencies_ms)))
        final_rep = self._shard_sum.finalize_report(global_acc)
        return StreamingBenchReport(
            produced, batches, final_rep.active_count, elapsed, produced / elapsed,
            batch_latencies_ms[p95_idx], peak_bytes / 1024.0, peak_bytes / float(max(1, produced)),
            final_rep.digest_hex,
        )
