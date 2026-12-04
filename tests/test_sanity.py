"""Sanity tests for the prefill cost model. Pure stdlib unittest (+ PyYAML)."""

import csv
import os
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hpca27 import evaluate, models                                  # noqa: E402
from hpca27.blocks import LayerCost, vector_result                   # noqa: E402
from hpca27.breakdown import TTFTBreakdown                           # noqa: E402
from hpca27.hardware import load_systems                             # noqa: E402
from hpca27.ops import GPU, GemmOp, eval_gemm                        # noqa: E402
from hpca27.op_flops import per_chip_flops                           # noqa: E402
from hpca27.overlap import (OverlapProfile, attention_overlap,       # noqa: E402
                            gemm_collective_overlap)
from hpca27.overlap_calibration import (                            # noqa: E402
    calibration_points, inferred_b200_ar_speedups, overlap_profile,
    paper_speedups)
from hpca27.strategy import (ParallelPlan, check, enumerate_plans,    # noqa: E402
                             feasible_plans)
from hpca27.topology import Hierarchical, Mesh2D, SwitchDomain       # noqa: E402
from hpca27.workload import (DATASET_MEAN_SEQ, make_batch,           # noqa: E402
                             trace_mean)

SYSTEMS = load_systems()
MAIN_SYSTEMS = ['dgx_h100_2x8', 'dgx_b200_1x8', 'dgx_b200_4tb',
                'wafer_b200_8', 'wafer_lightening_16']


class TestRoofline(unittest.TestCase):
    def test_gemm_matches_hand_calculation(self):
        chip = SYSTEMS['dgx_h100_2x8'].chip
        m = k = n = 4096
        op = GemmOp('t', m, k, n, GPU, 'int8')
        res = eval_gemm(op, chip)
        # 2*m*k*n FLOP at 1979 TOPS * 0.8 MFU
        expect_compute = 2 * m * k * n / (1979.0 * 0.8 * 1e3)
        self.assertAlmostEqual(res.t_compute_ns, expect_compute, places=6)
        # HBM traffic is FP16 even though tensor-core arithmetic is INT8:
        # bytes = (m*k + k*n + m*n) * 2 B at 3.35 TB/s.
        expect_hbm = 3 * m * k * 2 / (3.35 * 1e3)
        self.assertAlmostEqual(res.t_hbm_ns, expect_hbm, places=6)
        self.assertAlmostEqual(res.t_ns, max(expect_compute, expect_hbm), places=6)

    def test_fp16_is_half_of_int8(self):
        chip = SYSTEMS['dgx_h100_2x8'].chip
        i8 = eval_gemm(GemmOp('a', 512, 512, 512, GPU, 'int8'), chip)
        f16 = eval_gemm(GemmOp('b', 512, 512, 512, GPU, 'fp16'), chip)
        self.assertAlmostEqual(f16.t_compute_ns / i8.t_compute_ns, 2.0, places=6)
        self.assertEqual(i8.memory_precision, 'fp16')
        self.assertAlmostEqual(i8.t_hbm_ns, f16.t_hbm_ns, places=6)

    def test_experiment_memory_and_communication_precisions(self):
        for name, system in SYSTEMS.items():
            with self.subTest(system=name):
                self.assertEqual(system.chip.hbm_precision, 'fp16')
                self.assertEqual(system.comm_precision, 'fp8')
                self.assertEqual(system.ep_comm_precision, 'fp8')

    def test_roofline_sum_mode_is_slower(self):
        chip = SYSTEMS['dgx_h100_2x8'].chip
        op = GemmOp('t', 1024, 1024, 1024, GPU, 'int8')
        self.assertGreater(eval_gemm(op, chip, 'sum').t_ns,
                           eval_gemm(op, chip, 'max').t_ns)

    def test_breakdown_keeps_exposed_and_total_hbm_separate(self):
        chip = SYSTEMS['dgx_h100_2x8'].chip
        # This small GEMM is memory-bound under the default max roofline.
        res = eval_gemm(GemmOp('t', 32, 4096, 32, GPU, 'int8'), chip)
        cost = LayerCost()
        cost.add_op(res)
        self.assertAlmostEqual(cost.breakdown.compute_gpu_linear_ns,
                               res.t_compute_ns)
        self.assertEqual(cost.breakdown.compute_gpu_nonlinear_ns, 0.0)
        self.assertAlmostEqual(cost.breakdown.hbm_total_ns, res.t_hbm_ns)
        self.assertAlmostEqual(
            cost.breakdown.hbm_ns,
            max(0.0, res.t_ns - res.t_compute_ns))
        self.assertGreaterEqual(cost.breakdown.hbm_total_ns,
                                cost.breakdown.hbm_ns)
        # The diagnostic total must not be added to the critical-path identity.
        self.assertAlmostEqual(cost.breakdown.total_ns, cost.t_ns)

    def test_gpu_compute_is_split_into_linear_and_nonlinear(self):
        system = SYSTEMS['dgx_h100_2x8']
        linear = eval_gemm(
            GemmOp('linear', 512, 512, 512, GPU, 'int8'), system.chip)
        nonlinear = vector_result('nonlinear', 67_000, system)
        cost = LayerCost()
        cost.add_op(linear)
        cost.add_op(nonlinear)
        bd = cost.breakdown
        self.assertAlmostEqual(bd.compute_gpu_linear_ns,
                               linear.t_compute_ns)
        self.assertAlmostEqual(bd.compute_gpu_nonlinear_ns,
                               nonlinear.t_compute_ns)
        self.assertAlmostEqual(
            bd.compute_gpu_ns,
            bd.compute_gpu_linear_ns + bd.compute_gpu_nonlinear_ns)


class TestTopology(unittest.TestCase):
    def setUp(self):
        self.topos = {
            'switch': SwitchDomain(16, 1.8),
            'hier': Hierarchical(2, 8, 0.9, 0.1),
            'mesh': Mesh2D(4, 4, 4.0),
        }

    def test_single_rank_collectives_are_free(self):
        for name, t in self.topos.items():
            with self.subTest(name):
                self.assertEqual(t.allreduce_ns(1 << 20, 1), 0.0)
                self.assertEqual(t.all2all_ns(1 << 20, 1), 0.0)
                self.assertEqual(t.allgather_ns(1 << 20, 1), 0.0)

    def test_allreduce_monotonic_in_bytes(self):
        for name, t in self.topos.items():
            with self.subTest(name):
                small = t.allreduce_ns(1 << 20, 8)
                large = t.allreduce_ns(1 << 24, 8)
                self.assertGreater(large, small)

    def test_mesh_is_faster_than_nvlink_for_the_same_ranks(self):
        # 4 TB/s per D2D link vs 1.8 TB/s per-GPU NVLink egress
        nbytes = 128 << 20
        self.assertLess(self.topos['mesh'].allreduce_ns(nbytes, 16),
                        self.topos['switch'].allreduce_ns(nbytes, 16))

    def test_hierarchical_penalises_crossing_nodes(self):
        t = self.topos['hier']
        nbytes = 128 << 20
        per_rank_8 = t.allreduce_ns(nbytes, 8) / 8
        per_rank_16 = t.allreduce_ns(nbytes, 16) / 16
        self.assertGreater(per_rank_16, per_rank_8 * 0.5,
                           'crossing InfiniBand should not look free')

    def test_subgroup_of_hierarchical_stays_in_a_node(self):
        sub = self.topos['hier'].subgroup(8)
        self.assertIsInstance(sub, SwitchDomain)
        self.assertEqual(sub.n_chips, 8)
        self.assertEqual(sub.link_bw_tbps_bidir, 0.9)

    def test_slow_group_counts(self):
        self.assertEqual(self.topos['hier'].n_slow_groups, 2)
        self.assertEqual(self.topos['switch'].n_slow_groups, 1)
        self.assertEqual(self.topos['mesh'].n_slow_groups, 1)


class TestOverlap(unittest.TestCase):
    def test_pipeline_never_below_optical_work(self):
        st = attention_overlap(t_q=10, t_k=10, t_v=10, t_sv=20, t_elec_qk=500,
                               t_to_elec=5, t_from_elec=5, mode='pipeline',
                               n_chunks=8)
        self.assertGreaterEqual(st.t_total_ns, st.t_optical_ns)
        self.assertAlmostEqual(st.t_total_ns, st.t_optical_ns + st.t_exposed_ns,
                               places=9)

    def test_more_chunks_never_slower(self):
        kw = dict(t_q=100, t_k=100, t_v=100, t_sv=200, t_elec_qk=300,
                  t_to_elec=10, t_from_elec=10)
        times = [attention_overlap(**kw, mode='pipeline', n_chunks=n).t_total_ns
                 for n in (1, 2, 4, 8, 16)]
        for a, b in zip(times, times[1:]):
            self.assertLessEqual(b, a + 1e-9)

    def test_serial_is_the_upper_bound(self):
        kw = dict(t_q=100, t_k=100, t_v=100, t_sv=200, t_elec_qk=300,
                  t_to_elec=10, t_from_elec=10)
        serial = attention_overlap(**kw, mode='serial').t_total_ns
        pipe = attention_overlap(**kw, mode='pipeline', n_chunks=8).t_total_ns
        self.assertLess(pipe, serial)
        self.assertAlmostEqual(serial - pipe,
                               attention_overlap(**kw, mode='pipeline',
                                                 n_chunks=8).t_saved_ns,
                               places=9)


class TestGemmCollectiveOverlap(unittest.TestCase):
    def test_off_and_single_chunk_are_serial(self):
        off = gemm_collective_overlap(100, 60, OverlapProfile())
        one = gemm_collective_overlap(
            100, 60, OverlapProfile(enabled=True, effective_chunks=1,
                                    eta=1.0))
        self.assertEqual(off.t_total_ns, 160)
        self.assertEqual(one.t_total_ns, 160)
        self.assertEqual(off.t_hidden_ns, 0)

    def test_ideal_pipeline_bound(self):
        p = OverlapProfile(enabled=True, scenario='ideal',
                           effective_chunks=8, eta=1.0)
        st = gemm_collective_overlap(100, 60, p)
        self.assertAlmostEqual(st.t_total_ns, 100 + 60 / 8)
        self.assertAlmostEqual(st.t_ideal_ns, st.t_total_ns)
        self.assertAlmostEqual(st.t_hidden_ns, 60 * 7 / 8)

    def test_resource_and_tile_overheads_are_explicit(self):
        p = OverlapProfile(enabled=True, effective_chunks=8, eta=0.5,
                           gemm_slowdown=1.1, tile_overhead_ns=7)
        st = gemm_collective_overlap(100, 60, p)
        self.assertAlmostEqual(st.t_overhead_ns, 17)
        self.assertAlmostEqual(st.t_total_ns,
                               100 + 60 + 17 - 0.5 * 60 * 7 / 8)

    def test_invalid_eta_rejected(self):
        with self.assertRaises(ValueError):
            gemm_collective_overlap(
                1, 1, OverlapProfile(enabled=True, eta=1.1))

    def test_paper_ratios_and_b200_inference(self):
        curves = paper_speedups()
        self.assertAlmostEqual(curves['h100_gemm_ar'][2048], 29 / 20)
        self.assertAlmostEqual(curves['h100_gemm_rs'][4096], 140 / 114)
        inferred = inferred_b200_ar_speedups()
        expect = (223 / 137) * (107 / 73) / (140 / 114)
        self.assertAlmostEqual(inferred[4096], expect)

    def test_calibrated_eta_is_bounded_and_residual_not_moved_to_wafer(self):
        for kind in ('h100_ar', 'b200_ar'):
            points = calibration_points(kind)
            self.assertTrue(points)
            self.assertTrue(all(0 <= p.eta_overlap <= 1 for p in points))
        wafer = overlap_profile('wafer_b200_8', 4096, 512, 4096, 8,
                                mode='on', scenario='optimistic')
        self.assertEqual(wafer.non_overlap_residual_ns, 0)
        self.assertEqual(wafer.evidence_level, 'topology_extrapolation')

    def test_h100_cross_node_is_marked_as_extrapolation(self):
        p = overlap_profile('dgx_h100_2x8', 4096, 512, 4096, 16,
                            mode='on', scenario='conservative')
        self.assertTrue(p.shape_extrapolated)
        self.assertEqual(p.evidence_level,
                         'paper_shape_or_topology_extrapolation')


class TestWorkload(unittest.TestCase):
    def test_dataset_means_match_the_traces(self):
        for name, declared in DATASET_MEAN_SEQ.items():
            self.assertAlmostEqual(trace_mean(name), declared, delta=1.0)

    def test_mean_mode_aggregates(self):
        b = make_batch('code', 16, 'mean')
        self.assertEqual(b.total_tokens, 16 * 2048)
        self.assertEqual(b.attn_pair_sum, 16 * 2048 ** 2)
        self.assertEqual(b.causal_pair_sum, 16 * 2048 * 2049 // 2)

    def test_sample_mode_is_reproducible_and_variable(self):
        a = make_batch('conv', 32, 'sample', seed=7)
        b = make_batch('conv', 32, 'sample', seed=7)
        self.assertEqual(a.seqs, b.seqs)
        self.assertGreater(len(set(a.seqs)), 1)


class TestDenseOperatorAlignment(unittest.TestCase):
    """Dense logical FLOPs are locked to Dense_Model_Operator_Alignment."""

    MODEL_NAMES = {
        'Llama2_7B': 'Llama 2 7B',
        'GPT3_76B': 'GPT-like 76.1B',
        'GPT3_175B': 'GPT-3 175B',
    }
    DATASETS = {'conv': 'Conversation', 'code': 'Code'}
    OPERATOR_COLUMNS = {
        'Token + position embedding add': 'embedding_add_flops',
        'Attention RMSNorm': 'attention_norm_flops',
        'Attention LayerNorm': 'attention_norm_flops',
        'Fused QKV projection': 'qkv_proj_flops',
        'Query projection': 'q_proj_flops',
        'Key projection': 'k_proj_flops',
        'Value projection': 'v_proj_flops',
        'Q/K RoPE': 'rope_flops',
        'QxK^T': 'qk_flops',
        'Scale + causal softmax': 'softmax_flops',
        'Attention probability x V (SxV/PV)': 'sv_flops',
        'Attention output projection': 'o_proj_flops',
        'Attention residual add': 'attention_residual_flops',
        'FFN RMSNorm': 'ffn_norm_flops',
        'FFN LayerNorm': 'ffn_norm_flops',
        'SwiGLU gate projection': 'ffn_gate_flops',
        'SwiGLU up projection': 'ffn_up_flops',
        'FFN up projection': 'ffn_up_flops',
        'SiLU + element-wise multiply': 'ffn_activation_flops',
        'GELU': 'ffn_activation_flops',
        'SwiGLU down projection': 'ffn_down_flops',
        'FFN down projection': 'ffn_down_flops',
        'FFN residual add': 'ffn_residual_flops',
        'Final RMSNorm': 'final_norm_flops',
        'Final LayerNorm': 'final_norm_flops',
        'LM head (last token/sequence)': 'lm_head_flops',
    }

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'Dense_Model_Operator_Alignment',
            'dense_operator_compute_b16.csv')
        with open(path, encoding='utf-8-sig', newline='') as f:
            cls.alignment_rows = list(csv.DictReader(f))

    @staticmethod
    def _logical_counts(model_name: str, dataset: str,
                        batch_size: int) -> dict[str, float]:
        model = models.get_model(model_name)
        batch = make_batch(dataset, batch_size, 'mean')
        result = SimpleNamespace(plan=ParallelPlan(tp=1, dp=1, pp=1))
        return per_chip_flops(model, batch, result)

    def test_b16_full_model_totals_match_reference_exactly(self):
        for registry_name, alignment_name in self.MODEL_NAMES.items():
            for dataset, alignment_dataset in self.DATASETS.items():
                with self.subTest(model=registry_name, dataset=dataset):
                    rows = [
                        row for row in self.alignment_rows
                        if row['model'] == alignment_name
                        and row['dataset'] == alignment_dataset]
                    actual = self._logical_counts(registry_name, dataset, 16)
                    for row in rows:
                        column = self.OPERATOR_COLUMNS[row['operator']]
                        with self.subTest(operator=row['operator']):
                            self.assertEqual(round(actual[column]),
                                             int(row['total_ops']))
                    self.assertEqual(round(actual['total_flops']),
                                     sum(int(row['total_ops']) for row in rows))

    def test_b128_is_linear_extension_of_b16(self):
        for model_name in self.MODEL_NAMES:
            for dataset in self.DATASETS:
                with self.subTest(model=model_name, dataset=dataset):
                    b16 = self._logical_counts(
                        model_name, dataset, 16)['total_flops']
                    b128 = self._logical_counts(
                        model_name, dataset, 128)['total_flops']
                    self.assertEqual(round(b128), round(8 * b16))

    def test_gpt_and_llama_architectures_are_distinct(self):
        llama = models.get_model('Llama2_7B')
        gpt = models.get_model('GPT3_76B')
        self.assertEqual(llama.ffn_type, 'swiglu')
        self.assertEqual(llama.norm_type, 'rmsnorm')
        self.assertFalse(llama.qkv_fused)
        self.assertEqual(gpt.ffn_type, 'gelu')
        self.assertEqual(gpt.norm_type, 'layernorm')
        self.assertTrue(gpt.qkv_fused)
        self.assertEqual(gpt.dense_ffn_params_per_layer,
                         2 * gpt.hidden * gpt.inter)


class TestMoEOperatorAlignment(unittest.TestCase):
    """DeepSeek MHA-40 logical ops are locked to the MoE reference package."""

    DATASETS = {'conv': 'Conversation', 'code': 'Code'}

    @classmethod
    def setUpClass(cls):
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'MoE_Model_Operator_Alignment',
            'moe_operator_compute_b16_ds_mha40.csv')
        with open(path, encoding='utf-8-sig', newline='') as f:
            cls.alignment_rows = list(csv.DictReader(f))

    @staticmethod
    def _logical_counts(dataset: str, batch_size: int) -> dict[str, float]:
        model = models.get_model('Deepseek_V2_236B')
        batch = make_batch(dataset, batch_size, 'mean')
        result = SimpleNamespace(plan=ParallelPlan(tp=1, dp=1, pp=1))
        return per_chip_flops(model, batch, result)

    @staticmethod
    def _actual_by_reference_operator(actual: dict[str, float]) -> dict[str, float]:
        return {
            'Attention RMSNorm': actual['attention_norm_flops'],
            'Fused QKV projection (MHA-40)': actual['qkv_proj_flops'],
            'Q/K RoPE (MHA-40)': actual['rope_flops'],
            'Q×Kᵀ (40-head MHA)': actual['qk_flops'],
            'Scale + causal softmax': actual['softmax_flops'],
            'Attention probability × V': actual['sv_flops'],
            'Attention output projection': actual['o_proj_flops'],
            'Attention residual add': actual['attention_residual_flops'],
            'FFN/MoE RMSNorm': actual['ffn_norm_flops'],
            'MoE gate/router linear': actual['router_flops'],
            'Grouped router softmax + Top-k': actual['router_select_flops'],
            'SwiGLU gate projection(s)': (
                actual['ffn_gate_flops'] + actual['moe_gate_flops']
                + actual['shared_ffn_gate_flops']),
            'SwiGLU up projection(s)': (
                actual['ffn_up_flops'] + actual['moe_up_flops']
                + actual['shared_ffn_up_flops']),
            'SiLU + element-wise multiply': (
                actual['ffn_activation_flops'] + actual['moe_activation_flops']
                + actual['shared_ffn_activation_flops']),
            'SwiGLU down projection(s)': (
                actual['ffn_down_flops'] + actual['moe_down_flops']
                + actual['shared_ffn_down_flops']),
            'Gate-weight reduce + shared-expert add': actual['moe_reduce_flops'],
            'FFN residual add': actual['ffn_residual_flops'],
            'Final RMSNorm': actual['final_norm_flops'],
            'LM head (last token/sequence)': actual['lm_head_flops'],
        }

    def test_b16_full_model_operators_match_mha40_reference_exactly(self):
        for dataset, alignment_dataset in self.DATASETS.items():
            with self.subTest(dataset=dataset):
                rows = [row for row in self.alignment_rows
                        if row['dataset'] == alignment_dataset]
                expected: dict[str, int] = {}
                for row in rows:
                    expected[row['operator']] = (
                        expected.get(row['operator'], 0)
                        + int(row['total_ops']))
                actual = self._logical_counts(dataset, 16)
                by_operator = self._actual_by_reference_operator(actual)
                self.assertEqual(set(by_operator), set(expected))
                for operator, count in by_operator.items():
                    with self.subTest(operator=operator):
                        self.assertEqual(round(count), expected[operator])
                self.assertEqual(round(actual['total_flops']),
                                 sum(expected.values()))

    def test_b128_is_linear_extension_of_b16(self):
        for dataset in self.DATASETS:
            with self.subTest(dataset=dataset):
                b16 = self._logical_counts(dataset, 16)
                b128 = self._logical_counts(dataset, 128)
                for operator, value in self._actual_by_reference_operator(
                        b16).items():
                    self.assertEqual(
                        round(self._actual_by_reference_operator(b128)[operator]),
                        round(8 * value), operator)
                self.assertEqual(round(b128['total_flops']),
                                 round(8 * b16['total_flops']))

    def test_mha40_architecture_parameters_match_reference(self):
        model = models.get_model('Deepseek_V2_236B')
        self.assertEqual((model.layers, model.dense_layers,
                          model.sparse_layers), (60, 1, 59))
        self.assertEqual((model.hidden, model.heads, model.kv_heads,
                          model.head_dim), (5120, 40, 40, 128))
        self.assertEqual(model.vocab, 102400)
        self.assertTrue(model.qkv_fused)


class TestStrategy(unittest.TestCase):
    def test_70b_does_not_fit_undivided_on_h100(self):
        model = models.get_model('Llama2_70B')
        system = SYSTEMS['dgx_h100_2x8']
        # 69 GB of INT8 weights plus KV cache for a 128x2048 batch
        tokens = 128 * 2048
        feas = check(model, system, ParallelPlan(tp=1, dp=1, pp=1), tokens)
        self.assertFalse(feas.ok)
        plans = feasible_plans(model, system, 128, tokens)
        self.assertTrue(plans)
        self.assertTrue(all(p.dp == 1 for p in plans))
        self.assertTrue(all(p.tp * p.pp > 1 for p in plans),
                        'DP=1 requires TP/PP sharding to fit this batch')

    def test_pp_capped_by_topology(self):
        model = models.get_model('Llama2_7B')
        tokens = 16 * 2048
        for name, expect in (('dgx_h100_2x8', 2), ('dgx_b200_1x8', 1),
                             ('dgx_b200_4tb', 1),
                             ('wafer_lightening_16', 1)):
            with self.subTest(name):
                plans = [p for p, _ in enumerate_plans(model, SYSTEMS[name], 16,
                                                       tokens)]
                self.assertEqual(max(p.pp for p in plans), expect)

    def test_dgx_b200_4tb_is_bandwidth_only_control(self):
        base = SYSTEMS['dgx_b200_1x8']
        control = SYSTEMS['dgx_b200_4tb']
        self.assertIs(control.chip, base.chip)
        self.assertEqual(control.n_chips, base.n_chips)
        self.assertEqual(control.gemm_precision, base.gemm_precision)
        self.assertEqual(control.qk_precision, base.qk_precision)
        self.assertEqual(control.comm_precision, base.comm_precision)
        self.assertEqual(control.ep_comm_precision, base.ep_comm_precision)
        self.assertEqual(control.topology.n_chips, base.topology.n_chips)
        self.assertEqual(control.topology.latency_us, base.topology.latency_us)
        self.assertEqual(control.topology.bandwidth_utilization,
                         base.topology.bandwidth_utilization)
        self.assertEqual(base.topology.link_bw_tbps_bidir, 1.8)
        self.assertEqual(control.topology.link_bw_tbps_bidir, 4.0)

    def test_moe_expert_parallel_is_offered(self):
        model = models.get_model('Qwen3_30B_A3B')
        for name in ('dgx_b200_1x8', 'wafer_lightening_16'):
            with self.subTest(name):
                system = SYSTEMS[name]
                plans = feasible_plans(model, system, 16, 16 * 2048)
                self.assertTrue(plans)
                self.assertTrue(all(p.expert_parallel for p in plans))
                self.assertTrue(all(p.ep == p.tp * p.dp for p in plans))
                self.assertTrue(any(p.ep == system.n_chips for p in plans))

    def test_dense_dp_depends_on_batch_and_is_pruned_by_memory(self):
        model = models.get_model('Llama2_7B')
        for batch_size, expected_dp in ((16, 2), (128, 1)):
            plans = feasible_plans(model, SYSTEMS['dgx_b200_1x8'],
                                   batch_size, batch_size * 2048)
            self.assertTrue(plans)
            self.assertTrue(all(p.dp == expected_dp for p in plans))
        large = models.get_model('GPT3_175B')
        large_plans = feasible_plans(large, SYSTEMS['dgx_h100_2x8'],
                                     16, 16 * 2048)
        self.assertTrue(large_plans)
        self.assertTrue(all(p.dp == 2 for p in large_plans))
        self.assertTrue(all(p.tp * p.pp > 1 for p in large_plans))

    def test_bandwidth_utilization_increases_time(self):
        peak = SwitchDomain(8, 1.8, bandwidth_utilization=1.0)
        derated = SwitchDomain(8, 1.8, bandwidth_utilization=0.8)
        self.assertGreater(derated.allreduce_ns(1 << 28, 8),
                           peak.allreduce_ns(1 << 28, 8))


class TestEndToEnd(unittest.TestCase):
    """Every configuration in the sweep, checked for internal consistency."""

    def test_breakdown_sums_to_ttft_everywhere(self):
        for model_name in models.all_models():
            model = models.get_model(model_name)
            for sys_name in MAIN_SYSTEMS:
                for bs in (16, 128):
                    for ds in ('code', 'conv'):
                        with self.subTest(model=model_name, system=sys_name,
                                          batch=bs, dataset=ds):
                            batch = make_batch(ds, bs, 'mean')
                            res = evaluate.select_best(model, SYSTEMS[sys_name],
                                                       batch).best
                            # raises if the identity is violated
                            res.breakdown.assert_consistent(res.ttft_ns)
                            res.ttft_breakdown.assert_consistent(
                                res.ttft_ns)
                            self.assertAlmostEqual(
                                res.breakdown.compute_gpu_ns,
                                res.breakdown.compute_gpu_linear_ns
                                + res.breakdown.compute_gpu_nonlinear_ns,
                                delta=1e-5)
                            self.assertGreaterEqual(
                                res.breakdown.compute_electronic_exposed_ns,
                                0.0)
                            self.assertLessEqual(
                                res.breakdown.compute_electronic_exposed_ns,
                                res.breakdown.compute_electronic_ns
                                + res.breakdown.opt_elec_transfer_ns + 1e-6)
                            self.assertGreaterEqual(res.breakdown.hbm_total_ns,
                                                    res.breakdown.hbm_ns)
                            self.assertGreater(res.ttft_ns, 0)
                            self.assertGreater(res.throughput_tokens_per_s, 0)

    def test_pp_bubble_is_distributed_across_ttft_categories(self):
        model = models.get_model('Llama2_7B')
        system = SYSTEMS['dgx_h100_2x8']
        batch = make_batch('code', 16, 'mean')
        result = evaluate.select_best(model, system, batch).best
        self.assertGreater(result.plan.pp, 1)
        base = TTFTBreakdown.from_resource_breakdown(result.breakdown)
        self.assertAlmostEqual(
            result.ttft_breakdown.total_ns - base.total_ns,
            result.breakdown.pp_bubble_ns,
            delta=1e-5)

    def test_sample_mode_with_uniform_lengths_matches_mean_mode(self):
        model = models.get_model('Llama2_7B')
        system = SYSTEMS['dgx_b200_1x8']
        plan = ParallelPlan(tp=system.n_chips)
        mean_batch = make_batch('code', 16, 'mean')
        from hpca27.workload import PrefillBatch
        faux = PrefillBatch('code', 'sample', mean_batch.seqs)
        a = evaluate.run_prefill(model, system, mean_batch, plan)
        b = evaluate.run_prefill(model, system, faux, plan)
        self.assertAlmostEqual(a.ttft_ns, b.ttft_ns, places=6)

    def test_optical_electronic_overlap_helps_and_grows_with_seq_len(self):
        model = models.get_model('Llama2_7B')
        on = SYSTEMS['wafer_lightening_16']
        off = SYSTEMS['wafer_lightening_16_no_overlap']
        plan = ParallelPlan(tp=16)
        gains = []
        for ds in ('conv', 'code'):          # mean 1155 then 2048 tokens
            batch = make_batch(ds, 16, 'mean')
            t_on = evaluate.run_prefill(model, on, batch, plan).ttft_ns
            t_off = evaluate.run_prefill(model, off, batch, plan).ttft_ns
            self.assertLess(t_on, t_off, f'overlap should help on {ds}')
            gains.append(t_off - t_on)
        self.assertGreater(gains[1], gains[0],
                           'QK^T is O(S^2), so a longer prompt should gain more')

    def test_tp_overlap_works_on_all_main_systems(self):
        model = models.get_model('Llama2_7B')
        batch = make_batch('code', 16, 'mean')
        for name in MAIN_SYSTEMS:
            with self.subTest(system=name):
                base = SYSTEMS[name]
                plan = ParallelPlan(tp=base.n_chips)
                off = evaluate.run_prefill(
                    model, replace(base, comm_overlap_mode='off'), batch, plan)
                on = evaluate.run_prefill(
                    model, replace(base, comm_overlap_mode='on',
                                   comm_overlap_scenario='conservative'),
                    batch, plan)
                self.assertLess(on.ttft_ns, off.ttft_ns)
                self.assertGreater(on.breakdown.tp_overlap_saved_ns, 0)
                self.assertTrue(on.overlap_details)
                self.assertAlmostEqual(
                    sum(d.stats.t_hidden_ns for d in on.overlap_details),
                    on.breakdown.tp_overlap_saved_ns)
                on.breakdown.assert_consistent(on.ttft_ns)

    def test_tp_one_has_no_collective_overlap_gain(self):
        model = models.get_model('Llama2_7B')
        batch = make_batch('code', 16, 'mean')
        system = replace(SYSTEMS['dgx_b200_1x8'],
                         comm_overlap_mode='on',
                         comm_overlap_scenario='ideal')
        result = evaluate.run_prefill(
            model, system, batch,
            ParallelPlan(tp=1, dp=system.n_chips))
        self.assertEqual(result.breakdown.comm_tp_ns, 0)
        self.assertEqual(result.breakdown.tp_overlap_saved_ns, 0)

    def test_lightening_separates_two_overlap_mechanisms(self):
        model = models.get_model('Llama2_7B')
        batch = make_batch('code', 16, 'mean')
        system = replace(SYSTEMS['wafer_lightening_16'],
                         comm_overlap_mode='on',
                         comm_overlap_scenario='conservative')
        result = evaluate.run_prefill(
            model, system, batch, ParallelPlan(tp=16))
        self.assertGreater(result.breakdown.opt_elec_overlap_saved_ns, 0)
        self.assertGreater(result.breakdown.tp_overlap_saved_ns, 0)
        self.assertAlmostEqual(
            result.breakdown.overlap_saved_ns,
            result.breakdown.opt_elec_overlap_saved_ns
            + result.breakdown.tp_overlap_saved_ns)

    def test_wafer_has_the_lowest_communication_share(self):
        model = models.get_model('Llama2_70B')
        batch = make_batch('code', 16, 'mean')
        shares = {}
        for name in MAIN_SYSTEMS:
            system = SYSTEMS[name]
            plan = ParallelPlan(tp=system.n_chips)
            res = evaluate.run_prefill(model, system, batch, plan)
            shares[name] = res.breakdown.comm_frac
        self.assertLess(shares['wafer_lightening_16'], shares['dgx_h100_2x8'])
        self.assertLess(shares['wafer_b200_8'], shares['dgx_h100_2x8'])

    def test_ep_all2all_scales_with_batch(self):
        model = models.get_model('Qwen3_30B_A3B')
        system = SYSTEMS['dgx_b200_1x8']
        plan = ParallelPlan(tp=1, dp=system.n_chips, expert_parallel=True)
        small = evaluate.run_prefill(model, system, make_batch('code', 16, 'mean'),
                                     plan).breakdown.comm_ep_ns
        large = evaluate.run_prefill(model, system, make_batch('code', 128, 'mean'),
                                     plan).breakdown.comm_ep_ns
        self.assertGreater(small, 0)
        self.assertAlmostEqual(large / small, 8.0, delta=0.5)

    def test_70b_compute_is_in_the_right_ballpark(self):
        """2*70e9*32768 FLOP over 16 H100 at 1979 TOPS * 0.8 MFU ~= 180 ms."""
        model = models.get_model('Llama2_70B')
        batch = make_batch('code', 16, 'mean')
        res = evaluate.run_prefill(model, SYSTEMS['dgx_h100_2x8'], batch,
                                   ParallelPlan(tp=8, pp=2, n_microbatches=16))
        ideal_ms = (2 * model.total_params * batch.total_tokens
                    / (16 * 1979e12 * 0.8) * 1e3)
        self.assertAlmostEqual(res.breakdown.compute_ns / 1e6, ideal_ms,
                               delta=0.35 * ideal_ms)


if __name__ == '__main__':
    unittest.main(verbosity=2)
