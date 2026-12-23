"""MuKV differential parity tests against upstream source and runtime/CLI integration tests."""
from contextlib import redirect_stderr
import csv
from dataclasses import replace
import importlib.util
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from transformers import (
    LlavaOnevisionConfig,
    LlavaOnevisionForConditionalGeneration,
    LlavaOnevisionVideoProcessor,
    Qwen2Config,
)

from model.mukv.cache import MuKVMultiGrainKVCache
from model.mukv.compression import (
    compress_block_kv,
    compute_fft_importance,
    compute_token_importance,
    select_tokens_with_dedup,
)
from model.mukv.config import MuKVConfig
from model.mukv.rerank import rerank_with_context
from model.mukv.runtime import MuKVRuntime
from video_qa import base, run_eval
from video_qa.methods import get_method, validate_arguments
from video_qa.mukv_offline_vqa import MuKVOfflineVQA
from video_qa.mukv_stream_vqa import MuKVStreamVQA


UPSTREAM_DIR = Path(__file__).resolve().parents[1] / 'MuKV'


def _load_upstream_module(module_file: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, UPSTREAM_DIR / 'model' / module_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tokenizer:
    eos_token_id = 31

    def __call__(self, text, **kwargs):
        ids = [3 + ord(c) % 27 for c in (text[:6] or 'q')]
        if kwargs.get('return_tensors') == 'pt':
            return SimpleNamespace(input_ids=torch.tensor([ids]))
        return SimpleNamespace(input_ids=ids)

    def decode(self, tokens, **kwargs):
        return ' '.join(map(str, tokens))


def tiny_model_and_processor():
    cfg = LlavaOnevisionConfig(
        text_config=Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
        ),
        vision_config=dict(
            model_type='siglip_vision_model',
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=8,
            patch_size=2,
        ),
        vision_feature_layer=-1,
        vision_feature_select_strategy='full',
    )
    model = LlavaOnevisionForConditionalGeneration(cfg).eval()
    video_processor = LlavaOnevisionVideoProcessor(
        size={'shortest_edge': 8}, crop_size={'height': 8, 'width': 8}
    )
    processor = SimpleNamespace(tokenizer=Tokenizer(), video_processor=video_processor)
    return model, processor


class MuKVTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(42)

    @unittest.skipUnless((UPSTREAM_DIR / 'model/mukv_rerank.py').exists(), 'requires supplied MuKV checkout')
    def test_upstream_cache_compression_and_rerank_parity(self):
        # Register stub `model.abstract_mukv`, `model.mukv_multigrain_kvcache`, `model.mukv_dualsignal_compression`
        # under temporary module names without polluting ReKV's top-level `model` package.
        orig_abstract = sys.modules.get('model.abstract_mukv')
        orig_mg = sys.modules.get('model.mukv_multigrain_kvcache')
        orig_ds = sys.modules.get('model.mukv_dualsignal_compression')
        try:
            abstract_mod = _load_upstream_module('abstract_mukv.py', 'model.abstract_mukv')
            sys.modules['model.abstract_mukv'] = abstract_mod
            mg_mod = _load_upstream_module('mukv_multigrain_kvcache.py', 'model.mukv_multigrain_kvcache')
            sys.modules['model.mukv_multigrain_kvcache'] = mg_mod
            ds_mod = _load_upstream_module('mukv_dualsignal_compression.py', 'model.mukv_dualsignal_compression')
            sys.modules['model.mukv_dualsignal_compression'] = ds_mod
            rr_mod = _load_upstream_module('mukv_rerank.py', '_upstream_mukv_rerank')
        finally:
            for key, prev in (
                ('model.abstract_mukv', orig_abstract),
                ('model.mukv_multigrain_kvcache', orig_mg),
                ('model.mukv_dualsignal_compression', orig_ds),
            ):
                if prev is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = prev

        # 1. Multi-grain KV store & retrieval parity
        grans = [49, 196, 784]
        ref_store = mg_mod.MuKVMultiGrainKVCache(grans, device='cpu')
        our_store = MuKVMultiGrainKVCache(grans, device='cpu')
        for gran in grans:
            for _ in range(5):
                kvs = [(torch.randn(1, 2, 7, 8), torch.randn(1, 2, 7, 8)) for _ in range(3)]
                rep = torch.randn(16)
                idx = torch.arange(7)
                info = {'original_tokens': gran, 'kept_tokens': 7, 'compression_ratio': 7 / gran}
                ref_store.store_kv_cache(gran, kvs, rep, idx, info)
                our_store.store_kv_cache(gran, kvs, rep, idx, info)

        self.assertEqual(our_store.get_stats(), ref_store.get_stats())
        q_vec = torch.randn(16)
        for gran in grans:
            ref_retrieved = ref_store.retrieve_kv_cache(gran, q_vec, topk=3)
            our_retrieved = our_store.retrieve_kv_cache(gran, q_vec, topk=3)
            self.assertEqual(len(our_retrieved), len(ref_retrieved))
            for ref_block, our_block in zip(ref_retrieved, our_retrieved):
                for (rk, rv), (ok, ov) in zip(ref_block, our_block):
                    torch.testing.assert_close(ok, rk, rtol=0, atol=0)
                    torch.testing.assert_close(ov, rv, rtol=0, atol=0)

        # 2. Dual-signal FFT + attention importance + deduplication parity
        UpstreamDS = ds_mod.MuKVDualSignalCompressionModel
        init_len = 5
        seq_len = 24
        for dtype in (torch.float32, torch.float16):
            kv_layers = [
                (torch.randn(1, 2, seq_len, 8, dtype=dtype), torch.randn(1, 2, seq_len, 8, dtype=dtype))
                for _ in range(6)
            ]
            attns = tuple(
                torch.softmax(torch.randn(1, 4, seq_len, init_len + seq_len, dtype=torch.float32), dim=-1).to(dtype)
                for _ in range(6)
            )
            for fft_method in ('diff', 'fft', 'spectral_entropy'):
                for strategy in ('last', 'second_last', 'last_5', 'middle'):
                    for unified in (False, True):
                        dummy = SimpleNamespace(
                            init_kv_cache=[(torch.zeros(1, 2, init_len, 8, dtype=dtype), None)],
                            attention_layer_strategy=strategy,
                            fft_enabled=True,
                            fft_method=fft_method,
                            use_unified_layer=unified,
                            attention_weight={49: 0.5, 196: 0.7, 784: 0.8},
                            fft_weight={49: 0.5, 196: 0.3, 784: 0.2},
                            dedup_enabled=True,
                        )
                        dummy._get_target_layer_idx = lambda n, d=dummy: UpstreamDS._get_target_layer_idx(d, n)
                        dummy._compute_fft_importance = (
                            lambda kvs, il, m, layer_idx=None, d=dummy: UpstreamDS._compute_fft_importance(
                                d, kvs, il, m, layer_idx=layer_idx
                            )
                        )
                        ref_imp = UpstreamDS._compute_token_importance(
                            dummy, attns, kv_layers, 49, method='attention_fft_weighted'
                        )
                        our_imp = compute_token_importance(
                            attns,
                            kv_layers,
                            init_len,
                            49,
                            importance_method='attention_fft_weighted',
                            fft_enabled=True,
                            fft_method=fft_method,
                            attention_weights={49: 0.5, 196: 0.7, 784: 0.8},
                            fft_weights={49: 0.5, 196: 0.3, 784: 0.2},
                            attention_layer_strategy=strategy,
                            use_unified_layer=unified,
                        )
                        torch.testing.assert_close(our_imp, ref_imp, rtol=0, atol=0, equal_nan=True)

            # Deduplication parity (tested in float32 where CPU mm matches)
            if dtype == torch.float32:
                dummy_dedup = SimpleNamespace(dedup_enabled=True)
                ref_idx = UpstreamDS._select_tokens_with_dedup(dummy_dedup, kv_layers, ref_imp, 8, 0.85)
                our_idx = select_tokens_with_dedup(kv_layers, our_imp, 8, 0.85, dedup_enabled=True)
                torch.testing.assert_close(our_idx, ref_idx, rtol=0, atol=0)

        # 3. Context-aware rerank parity
        UpstreamRR = rr_mod.MuKVRerankModel
        query_vec = torch.randn(16)
        coarse = [(torch.randn(16), float(0.9 - 0.1 * i), f'c{i}', i) for i in range(6)]
        medium = [(torch.randn(16), float(0.8 - 0.05 * i), f'm{i}', i) for i in range(8)]
        fine = [(torch.randn(16), float(0.75 - 0.04 * i), f'f{i}', i) for i in range(8)]
        for rev in (False, True):
            dummy_rr = SimpleNamespace(
                rerank_top_n=3, rerank_alpha=0.3, rerank_beta=0.3, rerank_reverse=rev
            )
            rc, rm, rf = UpstreamRR._rerank_with_context(
                dummy_rr, query_vec, list(coarse), list(medium), list(fine)
            )
            oc, om, of = rerank_with_context(
                query_vec, list(coarse), list(medium), list(fine),
                alpha=0.3, beta=0.3, top_n=3, reverse=rev,
            )
            self.assertEqual([(x[1], x[2], x[3]) for x in oc], [(x[1], x[2], x[3]) for x in rc])
            self.assertEqual([(x[1], x[2], x[3]) for x in om], [(x[1], x[2], x[3]) for x in rm])
            self.assertEqual([(x[1], x[2], x[3]) for x in of], [(x[1], x[2], x[3]) for x in rf])

    @torch.inference_mode()
    def test_runtime_streaming_matches_batch_and_preserves_init_cache(self):
        model, processor = tiny_model_and_processor()
        # With 8x8 image and patch_size=2 + 2x2 pooling, each frame yields 4 visual tokens.
        cfg = MuKVConfig(
            retrieve_size=6,
            granularities=(2, 4, 8),
            granularity_topks=(3, 2, 1),
            encode_chunk_size=3,
            enable_compression=True,
            keep_ratio_49=0.5,
            keep_ratio_196=0.5,
            keep_ratio_784=0.75,
            fft_method='fft',
            enable_rerank=True,
            dedup_enabled=True,
        )
        frames = np.stack([np.full((8, 8, 3), i * 30, dtype=np.uint8) for i in range(5)])

        batch_rt = MuKVRuntime(model, processor, cfg, n_frame_tokens=4)
        batch_rt.encode_init_prompt()
        init_len = batch_rt.init_kv_cache[0][0].shape[2]
        init_snapshot = [(k.clone(), v.clone()) for k, v in batch_rt.init_kv_cache]
        batch_rt.encode_video(frames, encode_chunk_size=3)

        # Verify init_kv_cache was never mutated and decoder returned to sdpa
        self.assertEqual(batch_rt.decoder.config._attn_implementation, 'sdpa')
        for (k0, v0), (k1, v1) in zip(init_snapshot, batch_rt.init_kv_cache):
            torch.testing.assert_close(k1, k0, rtol=0, atol=0)
            torch.testing.assert_close(v1, v0, rtol=0, atol=0)
        self.assertEqual(batch_rt.init_kv_cache[0][0].shape[2], init_len)

        # Streaming append_frame + flush must match batch encode_video bitwise
        stream_rt = MuKVRuntime(model, processor, cfg, n_frame_tokens=4)
        for idx, frame in enumerate(frames):
            stream_rt.append_frame(frame, float(idx))
        inputs = {'question': 'what happened?', 'prompt': stream_rt.get_prompt('what happened?')}
        ans_stream = stream_rt.question_answering(inputs, max_new_tokens=3)
        ans_batch = batch_rt.question_answering(inputs, max_new_tokens=3)
        self.assertEqual(ans_stream, ans_batch)
        self.assertEqual(stream_rt.calc_kv_cache_memory(), batch_rt.calc_kv_cache_memory())
        self.assertGreater(stream_rt.calc_kv_cache_memory(), 0)

        for gran in cfg.granularities:
            s_blocks = stream_rt.multigran_kv_store.kv_stores[gran]['keys']
            b_blocks = batch_rt.multigran_kv_store.kv_stores[gran]['keys']
            self.assertEqual(len(s_blocks), len(b_blocks))
            for sb, bb in zip(s_blocks, b_blocks):
                for (sk, sv), (bk, bv) in zip(sb, bb):
                    torch.testing.assert_close(sk, bk, rtol=0, atol=0)
                    torch.testing.assert_close(sv, bv, rtol=0, atol=0)

        # Repeated question must produce identical answer without mutating CPU archive
        mem_before = stream_rt.calc_kv_cache_memory()
        self.assertEqual(stream_rt.question_answering(inputs, max_new_tokens=3), ans_stream)
        self.assertEqual(stream_rt.calc_kv_cache_memory(), mem_before)

        # Uncompressed & single-stage retrieval modes also work cleanly
        uncompressed_rt = MuKVRuntime(
            model, processor, replace(cfg, enable_compression=False, enable_rerank=False), n_frame_tokens=4
        )
        uncompressed_rt.encode_video(frames[:2], encode_chunk_size=2)
        self.assertTrue(uncompressed_rt.question_answering(inputs, max_new_tokens=2))

        # Zero-frame cutoff (e.g. end_time=0) answers using init_kv_cache without error
        stream_rt.reset()
        self.assertEqual(stream_rt.calc_kv_cache_memory(), 0)
        self.assertTrue(stream_rt.question_answering(inputs, max_new_tokens=2))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    @torch.inference_mode()
    def test_cuda_fp16_runtime_round_trip(self):
        model, processor = tiny_model_and_processor()
        model = model.to(device='cuda:0', dtype=torch.float16).eval()
        cfg = MuKVConfig(
            retrieve_size=6,
            granularities=(2, 4, 8),
            granularity_topks=(3, 2, 1),
            encode_chunk_size=2,
            enable_compression=True,
            keep_ratio_49=0.5,
            keep_ratio_196=0.5,
            keep_ratio_784=0.75,
            fft_method='fft',
            enable_rerank=True,
        )
        runtime = MuKVRuntime(model, processor, cfg, n_frame_tokens=4)
        for i in range(4):
            runtime.append_frame(np.full((8, 8, 3), i * 40, dtype=np.uint8), float(i))
        inputs = {'question': 'describe scene', 'prompt': runtime.get_prompt('describe scene')}
        answer = runtime.question_answering(inputs, max_new_tokens=3)
        self.assertTrue(answer)
        self.assertEqual(runtime.decoder.config._attn_implementation, 'sdpa')
        for gran in cfg.granularities:
            for kv_layers in runtime.multigran_kv_store.kv_stores[gran]['keys']:
                self.assertTrue(all(k.device.type == 'cpu' and k.dtype == torch.float16 for k, _ in kv_layers))
        runtime.close()
        self.assertEqual(runtime.calc_kv_cache_memory(), 0)

    def test_cli_worker_round_trip_csv_export_and_dry_run(self):
        method = get_method('mukv')

        # Foreign flags must be rejected
        for flag, val in (('--budget_tokens', '8'), ('--segment_mode', 'semantic'), ('--clip_frame_num', '8')):
            args = run_eval.build_parser().parse_args(['--method', 'mukv', '--dataset', 'rvs_ego', flag, val])
            with self.assertRaises(ValueError):
                validate_arguments(args, method)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                base.build_parser('mukv').parse_args(['--anno_path', 'u', '--save_dir', 'u', flag, val])

        # Both space-separated and comma-separated granularities/topks round-trip cleanly
        args = run_eval.build_parser().parse_args([
            '--method', 'mukv', '--model', 'llava_ov_0.5b', '--dataset', 'rvs_ego',
            '--granularities', '49', '196', '784',
            '--granularity_topks', '16', '32', '16',
            '--keep_ratio_49', '0.2', '--fft_method', 'diff',
            '--enable_rerank', 'false', '--dedup_enabled', 'true',
        ])
        validate_arguments(args, method)
        self.assertEqual(args.sample_fps, 0.5)
        worker = base.build_parser('mukv').parse_args([
            '--model', 'llava_ov_0.5b', '--anno_path', 'unused', '--save_dir', 'unused',
            *method.worker_arguments(args),
        ])
        self.assertEqual(method.config(worker), method.config(args))
        self.assertFalse(method.config(worker).enable_rerank)
        self.assertTrue(method.config(worker).dedup_enabled)

        # Changing retrieve_size without granularity_topks scales automatically via 1/gran
        scaled = run_eval.build_parser().parse_args([
            '--method', 'mukv', '--dataset', 'mlvu', '--retrieve_size', '32',
        ])
        validate_arguments(scaled, method)
        self.assertEqual(sum(method.config(scaled).resolved_topks), 32)
        scaled_worker = base.build_parser('mukv').parse_args([
            '--anno_path', 'unused', '--save_dir', 'unused', *method.worker_arguments(scaled),
        ])
        self.assertEqual(method.config(scaled_worker), method.config(scaled))

        # StreamVQA & OfflineVQA CSV export with multi-row record_metadata
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            video_npy = root / 'video.npy'
            np.save(video_npy, np.zeros((6, 4, 4, 3), dtype=np.uint8))
            sample = dict(
                video_id='v1',
                video_path=str(video_npy),
                conversations=[
                    dict(question='q1?', answer='a1', end_time=2),
                    dict(question='q2?', answer='a2', end_time=4),
                ],
            )
            anno_file = root / 'anno.json'
            anno_file.write_text(json.dumps([sample]))
            mock_rt = Mock()
            mock_rt.get_prompt.side_effect = lambda q, mc=False: q
            mock_rt.question_answering.side_effect = ['pred1', 'pred2']
            with patch.object(method, 'load', return_value=(mock_rt, None)):
                base.work(MuKVStreamVQA, method='mukv', argv=[
                    '--anno_path', str(anno_file), '--save_dir', str(root), '--sample_fps', '1',
                    *method.worker_arguments(args),
                ])
            with (root / '1_0.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['method'], 'mukv')
            self.assertEqual(rows[0]['granularities'], '49,196,784')
            self.assertEqual(rows[0]['granularity_topks'], '16,32,16')
            self.assertEqual([r['pred_answer'] for r in rows], ['pred1', 'pred2'])

        # Verify run_methods.sh --dry-run accepts mukv
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            ['bash', str(repo_root / 'run_methods.sh'), '--dry-run', '-d', 'rvs_ego', 'mukv'],
            check=True, capture_output=True, text=True,
        )
        self.assertIn('--method mukv', proc.stdout)
        self.assertIn('--dataset rvs_ego', proc.stdout)

    def test_help_and_parser_do_not_import_mukv_runtime(self):
        script = (
            "import sys\n"
            "from video_qa import run_eval, base\n"
            "run_eval.build_parser()\n"
            "base.build_parser('mukv')\n"
            "assert 'model.mukv.runtime' not in sys.modules\n"
            "assert 'model.mukv.cache' not in sys.modules\n"
        )
        subprocess.run([sys.executable, '-c', script], check=True, capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
