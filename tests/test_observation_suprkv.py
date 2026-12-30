import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import numpy as np
from transformers import Qwen2Config, Qwen2ForCausalLM

from observation.data import EgoSchemaDataset
from observation.suprkv import compare, retrieval_statistics, expand_timeline_frame_states
from observation.engine import Cancelled, ObservationEngine
from observation.server import validate_params, ObservationService
from model.suprkv.cache import tensor_storage_bytes
from model.suprkv.profiling import StageProfiler


class CompressionParameterTests(unittest.TestCase):
    def test_head_budget_cohort_uses_local_labeled_egoschema_videos(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as root:
            ds = EgoSchemaDataset(root)
            ds.annotation.parent.mkdir()
            ds.video_path('a').parent.mkdir()
            rows = []
            for i, vid in enumerate(['a', 'b', 'c', 'unlabelled', 'missing']):
                rows.append(dict(video_idx=vid, question_idx=str(i), question='Which?',
                                 option=list('ABCDE'), answer='-1' if vid == 'unlabelled' else '2'))
                if vid != 'missing':
                    ds.video_path(vid).touch()
            pq.write_table(pa.Table.from_pylist(rows), ds.annotation)
            cohort = ds.cohort(2, 1, 2026)
            self.assertEqual(cohort, ds.cohort(2, 1, 2026))
            self.assertEqual(set(cohort['evaluation'] + cohort['calibration']), {'a', 'b', 'c'})
            self.assertEqual(len(cohort['evaluation']), 2)
            self.assertEqual(len(cohort['calibration']), 1)
            with self.assertRaisesRegex(ValueError, 'EgoSchema'):
                ds.cohort(3, 1, 2026)
            self.assertEqual(ds.cohort(3, 0, 2026)['calibration'], [])
        rvs = SimpleNamespace(get=lambda _: dict(conversations=[{}]))
        raw = dict(sample_id='movie:1', mode='compression', observe_head_budget=True)
        params = validate_params(raw, rvs)
        self.assertEqual((params['head_budget_videos'], params['head_budget_calibration']), (16, 4))
        for field, value in [('head_budget_videos', True), ('head_budget_videos', 0),
                             ('head_budget_calibration', -1), ('mode', 'video')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_params(dict(raw, **{field: value}), rvs)

    def test_head_retrieval_is_opt_in(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='q')]))
        raw = dict(sample_id='sample', mode='compression')
        self.assertFalse(validate_params(raw, dataset)['observe_head_retrieval'])
        self.assertTrue(validate_params(dict(raw, observe_head_retrieval=True), dataset)['observe_head_retrieval'])
        with self.assertRaisesRegex(ValueError, 'observe_head_retrieval'):
            validate_params(dict(raw, observe_head_retrieval=1), dataset)

    def test_frame_scoring_batch_validation_and_inactive_modes(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='q')]))
        raw = dict(sample_id='sample', mode='compression', scoring_strategy='frame_mean_query',
                   compression_granularity='head', scoring_scope='frame')
        self.assertEqual(validate_params(raw, dataset)['frame_score_batch_size'], 1)
        segment = validate_params(dict(raw, scoring_scope='segment', frame_score_batch_size=3), dataset)
        self.assertEqual(segment['scoring_scope'], 'segment')
        self.assertEqual(segment['frame_score_batch_size'], 1)
        self.assertEqual(validate_params(dict(sample_id='sample', mode='compression'), dataset)['scoring_scope'], 'frame')
        self.assertEqual(
            validate_params(dict(sample_id='sample', mode='compression', scoring_strategy='summary'), dataset)['scoring_scope'],
            'segment',
        )
        for invalid in ('batch', None, True):
            with self.assertRaisesRegex(ValueError, 'scoring_scope'):
                validate_params(dict(raw, scoring_scope=invalid), dataset)
        for size in (1, 3, 128, 256):
            self.assertEqual(validate_params(dict(raw, frame_score_batch_size=size), dataset)['frame_score_batch_size'], size)
        for size in (0, -1, True, 1.5, '3', None):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'frame_score_batch_size'):
                validate_params(dict(raw, frame_score_batch_size=size), dataset)
        layer = validate_params(dict(raw, frame_score_batch_size=3, compression_granularity='layer'), dataset)
        self.assertEqual(layer['scoring_scope'], 'frame')
        self.assertEqual(layer['frame_score_batch_size'], 3)
        self.assertEqual(validate_params(dict(raw, frame_score_batch_size=3, scoring_strategy='summary'), dataset)['frame_score_batch_size'], 1)
        self.assertNotIn('frame_score_batch_size', validate_params(dict(raw, mode='video'), dataset))

    def test_info_nucleus_and_rate_policy_validation(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='q')]))
        base = dict(sample_id='sample', mode='compression')
        defaults = validate_params(base, dataset)
        self.assertEqual(defaults['scoring_strategy'], 'frame_info_nucleus')
        self.assertEqual(defaults['scoring_scope'], 'frame')
        self.assertEqual(defaults['rate_policy'], 'info_bottleneck')
        self.assertEqual(defaults['compression_granularity'], 'head')
        self.assertEqual(defaults['qa_decay'], 0.9)
        ib = validate_params(dict(base, scoring_strategy='frame_info_nucleus', scoring_scope='frame',
                                  frame_score_batch_size=4, compression_granularity='head',
                                  rate_policy='info_bottleneck', summarizer_model_path=' /unused '), dataset)
        self.assertEqual(ib['scoring_strategy'], 'frame_info_nucleus')
        self.assertEqual(ib['scoring_scope'], 'frame')
        self.assertEqual(ib['frame_score_batch_size'], 4)
        self.assertEqual(ib['rate_policy'], 'info_bottleneck')
        self.assertIsNone(ib['summarizer_model_path'])
        seg = validate_params(dict(base, scoring_strategy='frame_info_nucleus', scoring_scope='segment',
                                   frame_score_batch_size=4), dataset)
        self.assertEqual(seg['scoring_scope'], 'segment')
        self.assertEqual(seg['frame_score_batch_size'], 1)
        for bad_policy in ('convex', '', None, True, 1):
            with self.subTest(bad_policy=bad_policy), self.assertRaisesRegex(ValueError, 'rate_policy'):
                validate_params(dict(base, rate_policy=bad_policy), dataset)
        self.assertNotIn('rate_policy', validate_params(dict(sample_id='sample', mode='video'), dataset))

    def test_compression_granularity_validation_and_default(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='q')]))
        base = dict(sample_id='sample', mode='compression')
        self.assertEqual(validate_params(base, dataset)['compression_granularity'], 'head')
        for mode in ('layer', 'head'):
            self.assertEqual(validate_params(dict(base, compression_granularity=mode), dataset)['compression_granularity'], mode)
        for invalid in ('heads', None, True, {}):
            with self.assertRaisesRegex(ValueError, 'compression_granularity'):
                validate_params(dict(base, compression_granularity=invalid), dataset)

    def test_observation_loads_hub_id_without_resolving_as_local_path(self):
        model_id = 'llava-hf/llava-onevision-qwen2-7b-ov-hf'
        engine = ObservationEngine(model_id, device='cpu', dtype='float32')
        with patch('transformers.LlavaOnevisionProcessor.from_pretrained') as processor_load, \
             patch('transformers.LlavaOnevisionForConditionalGeneration.from_pretrained') as model_load:
            model = model_load.return_value.eval.return_value
            model.config.text_config.model_type = 'qwen2'
            engine.load(lambda *args: None)
            engine.load(lambda *args: None)
            processor_load.assert_called_once_with(model_id)
            model_load.assert_called_once_with(
                model_id, dtype=torch.float32, device_map='cpu',
                attn_implementation='sdpa', low_cpu_mem_usage=True,
            )
            self.assertIs(engine.model, model)

    def test_dtype_validation_and_unlimited_frame_parameters(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='q')]))
        for dtype in ('float16', 'bfloat16', 'float32'):
            params = validate_params(dict(sample_id='sample', mode='compression', dtype=dtype), dataset)
            self.assertEqual(params['dtype'], dtype)
            self.assertIsNone(params['max_frames'])
        self.assertEqual(validate_params(dict(sample_id='sample'), dataset, 'bfloat16')['dtype'], 'bfloat16')
        self.assertEqual(validate_params(dict(sample_id='sample', segment_min_frames=10000), dataset)['segment_min_frames'], 10000)
        for count in (1, 128, 10000):
            self.assertEqual(validate_params(dict(sample_id='sample', max_frames=count), dataset)['max_frames'], count)
        self.assertEqual(validate_params(dict(sample_id='sample', max_frames=None), dataset),
                         validate_params(dict(sample_id='sample'), dataset))
        for bad in (dict(dtype='int8'), dict(dtype=None), dict(dtype=True), dict(dtype={}),
                    dict(max_frames=0), dict(max_frames=-1), dict(max_frames=1.5), dict(max_frames=True), dict(max_frames='8')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_params(dict(sample_id='sample', **bad), dataset)

    def test_service_reuses_same_dtype_and_releases_before_switching(self):
        import weakref
        service = object.__new__(ObservationService)
        service.args = SimpleNamespace(model_path='unused', device='cpu')
        service.engine = None
        created = []
        class Engine:
            def __init__(self, model_path, device, dtype):
                if created:
                    self.previous_released = created[-1]() is None
                self.dtype_name = dtype
                created.append(weakref.ref(self))
        with patch('observation.engine.ObservationEngine', Engine):
            service.select_dtype('float16')
            original = weakref.ref(service.engine)
            service.select_dtype('float16')
            self.assertEqual(len(created), 1)
            self.assertIs(original(), service.engine)
            service.select_dtype('bfloat16')
            self.assertTrue(service.engine.previous_released)
            self.assertIsNone(original())
            service.select_dtype('float32')
            self.assertTrue(service.engine.previous_released)
            self.assertEqual(service.engine.dtype_name, 'float32')

    def test_multiple_questions_validation(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='one'), dict(question='two')]))
        raw = dict(sample_id='sample', mode='compression', question_indices=[1, 0], custom_questions=['  Custom?  '])
        params = validate_params(raw, dataset)
        self.assertEqual(params['question_indices'], [1, 0])
        self.assertEqual(params['custom_questions'], ['Custom?'])
        custom_only = validate_params(dict(raw, question_indices=[]), dataset)
        self.assertEqual(custom_only['question_indices'], [])
        for bad in [dict(question_indices=[] , custom_questions=[]), dict(question_indices=[True]),
                    dict(question_indices=[2]), dict(question_indices=[0, 0]), dict(question_indices='0'),
                    dict(custom_questions=[' ']), dict(custom_questions=['q'*2001]), dict(custom_questions='question'),
                    dict(custom_questions=['q']*32), dict(mode='question')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_params(dict(raw, **bad), dataset)

    def test_retrieval_counts_deduplicate_layers_and_segment_members(self):
        frames = [dict(timestamp=i) for i in range(5)]
        run = dict(answers=[dict(hit_frames=[0, 0, 1, 3]), dict(hit_frames=[1, 2]), dict(hit_frames=[])])
        stats = retrieval_statistics(run, frames, {0:0, 1:0, 2:1, 3:1, 4:2})
        self.assertEqual([row['hits'] for row in stats['frame_hits']], [1, 2, 1, 1, 0])
        self.assertEqual([row['hits'] for row in stats['segment_hits']], [2, 2, 0])
        self.assertEqual([a['hit_segments'] for a in run['answers']], [[0, 1], [0, 1], []])
        missing_segments = retrieval_statistics(run, frames, {})
        self.assertEqual(missing_segments['segment_hits'], [])
        self.assertTrue(all(row['segment_id'] is None for row in missing_segments['frame_hits']))

    def test_parameters_and_invalid_budget_inputs(self):
        dataset = SimpleNamespace(get=lambda _: dict(conversations=[dict(question='q')]))
        params = validate_params(dict(sample_id='sample', mode='compression'), dataset)
        self.assertEqual(params['compression_budget_tokens'], 1024)
        for bad in [dict(compression_budget_tokens=0), dict(compression_budget_tokens=True),
                    dict(compression_topk=1, compression_recent_frames=2),
                    dict(compression_max_segment_frames=2, segment_min_frames=3)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_params(dict(params, **bad), dataset)
        normal = validate_params(dict(sample_id='sample'), dataset)
        self.assertNotIn('compression_budget_tokens', normal)
        self.assertIsNone(params['qa_budget_tokens'])
        self.assertEqual(params['qa_decay'], 0.9)
        self.assertEqual(params['distortion_exponent'], 1.25)
        self.assertEqual(params['novelty_clamp'], 4.0)
        self.assertEqual(params['novelty_power'], 1.0)
        custom = validate_params(dict(sample_id='sample', mode='compression', qa_budget_tokens=4096,
                                      qa_decay=0.85, distortion_exponent=1.5, novelty_clamp=3.0, novelty_power=0.5), dataset)
        self.assertEqual(custom['qa_budget_tokens'], 4096)
        self.assertAlmostEqual(custom['qa_decay'], 0.85)
        self.assertAlmostEqual(custom['distortion_exponent'], 1.5)
        self.assertAlmostEqual(custom['novelty_clamp'], 3.0)
        self.assertAlmostEqual(custom['novelty_power'], 0.5)
        for bad in [dict(qa_budget_tokens=0), dict(qa_budget_tokens=True), dict(qa_decay=0.0), dict(qa_decay=1.5),
                    dict(distortion_exponent=0.0), dict(novelty_clamp=0.5), dict(novelty_power=-0.1)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_params(dict(params, **bad), dataset)

    def test_cache_key_covers_compression_config_and_quantizer_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'data/movie/videos').mkdir(parents=True)
            (root/'model').mkdir()
            (root/'model/config.json').write_text('{}')
            (root/'data/movie/movienet_oe.json').write_text(json.dumps([
                dict(video_id='sample', video_path='sample.npy', conversations=[dict(question='q')])]))
            np.save(root/'data/movie/videos/sample.npy', np.zeros((2, 2, 2, 3), dtype=np.uint8))
            service = ObservationService(SimpleNamespace(data_root=root/'data', cache_dir=root/'cache',
                model_path=root/'model', device='cpu', dtype='float16'))
            try:
                params = validate_params(dict(sample_id='movie:0', mode='compression'), service.dataset)
                key = service.cache_key(params)
                self.assertNotEqual(key, service.cache_key(dict(params, dtype='bfloat16')))
                self.assertNotEqual(key, service.cache_key(dict(params, dtype='float32')))
                self.assertNotEqual(key, service.cache_key(dict(params, max_frames=1)))
                self.assertNotEqual(key, service.cache_key(dict(params, compression_budget_tokens=700)))
                self.assertNotEqual(key, service.cache_key(dict(params, compression_granularity='layer')))
                frame_params = dict(params, scoring_strategy='frame_mean_query', compression_granularity='head', scoring_scope='segment')
                self.assertNotEqual(service.cache_key(frame_params), service.cache_key(dict(frame_params, scoring_scope='frame')))
                self.assertNotEqual(service.cache_key(frame_params), service.cache_key(dict(frame_params, frame_score_batch_size=3)))
                info_params = dict(params, scoring_strategy='frame_info_nucleus', compression_granularity='head',
                                   scoring_scope='segment', rate_policy='legacy')
                self.assertNotEqual(service.cache_key(frame_params), service.cache_key(info_params))
                self.assertNotEqual(service.cache_key(info_params), service.cache_key(dict(info_params, scoring_scope='frame')))
                self.assertNotEqual(service.cache_key(info_params), service.cache_key(dict(info_params, rate_policy='info_bottleneck')))
                self.assertNotEqual(key, service.cache_key(dict(params, qa_budget_tokens=4096)))
                self.assertNotEqual(key, service.cache_key(dict(params, qa_decay=0.8)))
                self.assertNotEqual(key, service.cache_key(dict(params, distortion_exponent=1.5)))
                self.assertNotEqual(key, service.cache_key(dict(params, novelty_clamp=2.0)))
                self.assertNotEqual(key, service.cache_key(dict(params, novelty_power=0.5)))
                self.assertNotEqual(key, service.cache_key(dict(params, custom_questions=['another question'])))
                external = dict(params, summarizer_model_path='llava-hf/llava-onevision-qwen2-0.5b-ov-hf')
                self.assertNotEqual(key, service.cache_key(external))
                local = root/'summarizer'
                local.mkdir()
                (local/'config.json').write_text('{}')
                local_params = dict(params, summarizer_model_path=str(local))
                local_key = service.cache_key(local_params)
                (local/'config.json').write_text('{"changed": true}')
                self.assertNotEqual(local_key, service.cache_key(local_params))
                original_read = Path.read_bytes
                with patch.object(Path, 'read_bytes', lambda p: original_read(p) + (b'changed' if p.name == 'summarizer.py' else b'')):
                    self.assertNotEqual(service.cache_key(external), service.cache_key(params))
                    changed_external = service.cache_key(external)
                self.assertNotEqual(changed_external, service.cache_key(external))
                read = Path.read_bytes
                def changed(path):
                    value = read(path)
                    return value+b'\n# changed quantizer' if path.name=='quantization.py' else value
                with patch.object(Path, 'read_bytes', changed):
                    self.assertNotEqual(key, service.cache_key(params))
                # Hub IDs need no local config and must identify distinct cached results.
                service.args.model_path = 'llava-hf/llava-onevision-qwen2-7b-ov-hf'
                hub_key = service.cache_key(params)
                self.assertNotEqual(key, hub_key)
                self.assertEqual(hub_key, service.cache_key(params))
                service.args.model_path = 'llava-hf/llava-onevision-qwen2-0.5b-ov-hf'
                self.assertNotEqual(hub_key, service.cache_key(params))
            finally:
                service.close()

    def test_profile_nested_stages_are_exclusive(self):
        profiler = StageProfiler('cpu')
        with patch('model.suprkv.profiling.time.perf_counter', side_effect=[0., 1., 3., 5.]):
            with profiler.measure('parent'):
                with profiler.measure('child'):
                    pass
        self.assertEqual(profiler.seconds, {'child': 2., 'parent': 3.})
        self.assertEqual(sum(profiler.seconds.values()), 5.)
        x = torch.zeros(100)
        self.assertEqual(tensor_storage_bytes([x, x[:2]]), 400)
        self.assertEqual(tensor_storage_bytes([x, x[:2]], 'cuda'), 0)


class CompressionModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        self.llm = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=48,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=2048)).half().eval()
        self.llm.set_attn_implementation('sdpa')
        features = torch.randn(4, 196, 32).half()
        patches = torch.randn(4, 9, 4).half()
        class Tokenizer:
            eos_token_id = 31
            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))
            def decode(self, ids, **kwargs):
                return ' '.join(str(int(i)) for i in ids)
        def pixels(videos, **kwargs):
            return SimpleNamespace(pixel_values_videos=torch.tensor(videos))
        def visual(pixel_values, **kwargs):
            index = int(pixel_values[0])
            return SimpleNamespace(pooler_output=features[index:index+1], hidden_states=(patches[index:index+1],))
        self.observer = ObservationEngine('.', 'cpu', 'float16')
        self.observer.model = SimpleNamespace(model=SimpleNamespace(language_model=self.llm.model, get_video_features=visual),
            config=SimpleNamespace(vision_feature_layer=-1, vision_feature_select_strategy='full'),
            lm_head=self.llm.lm_head, dtype=torch.float16, parameters=self.llm.parameters)
        self.observer.processor = SimpleNamespace(tokenizer=Tokenizer(), video_processor=pixels)
        self.frames = [dict(index=i, timestamp=float(i)) for i in range(4)]
        self.record = dict(conversations=[dict(question='What happened?', answer='Never used as input')])
        self.params = dict(compression_budget_tokens=650, compression_topk=4, compression_recent_frames=2,
            compression_max_segment_frames=2, segment_min_frames=1, segment_ema_alpha=.2,
            summary_max_new_tokens=2, max_new_tokens=3, question_index=0)

    def test_cpu_head_budget_runs_distinct_egoschema_videos_with_mc_scoring(self):
        from observation.egoschema_head_budget import run_study
        frames = [dict(f, source_index=2*f['index']) for f in self.frames]
        cohort = dict(evaluation=['eval-a', 'eval-b'], calibration=['cal'])
        docs = {vid: dict(video_idx=vid, question_idx=vid, question='Which action?', option=list('ABCDE'), answer='2')
                for vid in cohort['calibration'] + cohort['evaluation']}
        params = dict(self.params, head_budget_cohort=cohort, head_budget_seed=2026, compression_budget_tokens=4096,
                      compression_topk=2, compression_recent_frames=1, scoring_strategy='frame_mean_query',
                      scoring_scope='frame')
        ds = SimpleNamespace(records=lambda: docs, video_path=lambda vid: vid)
        def study(engine):
            return run_study(engine, ds, params, lambda *_: None, lambda: None)
        tokenizer = self.observer.processor.tokenizer
        with patch.object(tokenizer, 'encode', create=True, side_effect=lambda text, **kw: [ord(text)-65]), \
             patch.object(tokenizer, 'decode', side_effect=lambda ids, **kw: chr(65+int(ids[0]))), \
             patch('observation.egoschema_head_budget.decode_frames', return_value=(list(range(4)), frames, {})) as decode:
            result = compare(self.observer, list(range(4)), frames, self.record, params,
                             lambda *_: None, lambda: None, head_budget=study)['compression_experiment']
        self.assertEqual([args.args[0] for args in decode.call_args_list], ['cal', 'eval-a', 'eval-b'])
        self.assertTrue(all(args.args[1] is params for args in decode.call_args_list))
        head = result['runs']['after']['head_budget']
        self.assertEqual(head['dataset'], 'EgoSchema')
        self.assertEqual(len(head['evaluation']), 2)
        self.assertTrue(head['calibration'][0]['usable'])
        self.assertEqual(head['evaluation'][0]['source_indices'], [0, 2, 4, 6])
        self.assertEqual(result['questions'][0]['question'], self.record['conversations'][0]['question'])
        rows = [v['questions'][0] for v in head['evaluation']]
        for q in rows:
            self.assertEqual(q['question'], 'Which action?')
            self.assertEqual(q['gold'], 2)
            self.assertEqual(set(q['policies']), {'native', 'equal', 'adaptive', 'shared_prob', 'fixed'})
            self.assertEqual({s['direction'] for s in q['swaps']}, {'suggested', 'reverse'})
            for swap in q['swaps']:
                self.assertAlmostEqual(swap['delta'], swap['margin']-q['policies']['equal']['margin'])
        for name, summary in head['policy_summary'].items():
            correct = sum(q['policies'][name]['generated_choice'] == q['gold'] for q in rows)
            self.assertEqual((summary['correct'], summary['total'], summary['accuracy']), (correct, 2, correct/2))

    def test_frame_scoring_batches_and_flushes_tail_in_observation(self):
        result = compare(self.observer, list(range(4)), self.frames, self.record,
            dict(self.params, scoring_strategy='frame_mean_query', compression_granularity='head',
                 frame_score_batch_size=3, compression_budget_tokens=10000, scoring_scope='frame'),
            lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'complete', result['runs'])
        self.assertEqual(result['config']['frame_score_batch_size'], 3)
        before, after = result['runs']['before'], result['runs']['after']
        self.assertEqual(after['model_stats']['frame_score_batch_size'], 3)
        self.assertEqual([c['scored_frames'] for c in after['commits']], [3, 1])
        self.assertTrue(all(c['trigger'] == 'frame_batch_commit' for c in after['commits']))
        self.assertEqual(after['cache']['counts']['scoring_failures'], 0)
        self.assertEqual(before['cache']['counts']['compressions'], 0)
        self.assertEqual(len(after['answers']), 1)
        self.assertTrue(all(p['frame_score_batch_size'] == 3 and p['scoring_scope'] == 'frame'
                            for p in after['timeline']))
        self.assertFalse(hasattr(self.llm.model, '_old_forward'))

    def test_frame_query_comparison_skips_summary_and_restores_native_forward(self):
        from model.suprkv.summarizer import OneVisionSummarizer
        decoder = self.observer.model.model.language_model
        original = decoder.forward
        with (patch.object(OneVisionSummarizer, 'load', side_effect=AssertionError('no load')),
              patch.object(OneVisionSummarizer, 'generate', side_effect=AssertionError('no summary'))):
            result = compare(self.observer, list(range(4)), self.frames, self.record,
                dict(self.params, scoring_strategy='frame_mean_query', summarizer_model_path='/missing/model'),
                lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'complete', result['runs'])
        self.assertIsNone(result['config']['summarizer_model_path'])
        self.assertEqual(result['method']['scoring_strategy'], 'frame_mean_query')
        self.assertEqual(result['method']['compression_score'], 'pre_softmax')
        self.assertEqual(decoder.forward, original)
        self.assertFalse(hasattr(decoder, '_old_forward'))
        after = result['runs']['after']
        self.assertEqual(after['model_stats']['model_instances'], 1)
        self.assertTrue(after['answers'])
        self.assertTrue(all(not c['summary_enabled'] for c in after['commits']))
        for stage in result['stages']:
            if stage['id'] in ('summarizer_vision_encoding', 'summary_generation', 'summary_query'):
                self.assertFalse(stage['enabled'])
                self.assertEqual(stage['after_seconds'], 0.)
        json.dumps(result, allow_nan=False)

    @torch.inference_mode()
    def test_bfloat16_and_float32_comparison_use_selected_model_dtype(self):
        original_visual = self.observer.model.model.get_video_features
        for dtype in (torch.bfloat16, torch.float32):
            self.llm.to(dtype)
            self.observer.model.dtype = dtype
            self.observer.dtype_name = str(dtype).removeprefix('torch.')
            def visual(**kwargs):
                self.assertEqual(kwargs['pixel_values'].dtype, dtype)
                output = original_visual(**kwargs)
                return SimpleNamespace(pooler_output=output.pooler_output.to(dtype),
                                       hidden_states=tuple(x.to(dtype) for x in output.hidden_states))
            self.observer.model.model.get_video_features = visual
            result = compare(self.observer, list(range(4)), self.frames, self.record,
                dict(self.params, compression_budget_tokens=5000), lambda *_: None, lambda: None)['compression_experiment']
            self.assertEqual(result['status'], 'complete', result['runs'])
            self.assertEqual(result['method']['dtype'], self.observer.dtype_name)
            for run in result['runs'].values():
                self.assertEqual(run['cache']['cache_dtype'], self.observer.dtype_name)
                self.assertTrue(run['answers'])

    @torch.inference_mode()
    def test_multiple_questions_share_video_cache_and_report_retrieval_hits(self):
        record = dict(conversations=self.record['conversations']+[dict(question='Second question?')])
        params = dict(self.params, question_indices=[1, 0], custom_questions=['Custom question?'])
        model = self.observer.model.model
        with tempfile.TemporaryDirectory() as directory, patch.object(model, 'get_video_features', wraps=model.get_video_features) as visual:
            result = compare(self.observer, list(range(4)), self.frames, record, dict(params, observe_head_retrieval=True),
                             lambda *_: None, lambda: None, artifact_dir=Path(directory))['compression_experiment']
            filenames = set()
            for run in result['runs'].values():
                for answer in run['answers']:
                    trace = answer['head_retrieval']
                    self.assertEqual(trace['kv_heads'], 2)
                    self.assertEqual(list(trace['recent_frame_ids']), [2, 3])
                    hits = set()
                    for layer, filename in enumerate(trace['layer_files']):
                        self.assertNotIn(filename, filenames)
                        filenames.add(filename)
                        data = json.loads((Path(directory) / filename).read_text())
                        self.assertEqual(data['layer'], layer)
                        self.assertEqual(np.shape(data['scores']), (4, len(data['frame_ids'])))
                        hits.update(data['selected_frame_ids'])
                    self.assertEqual(sorted(hits), answer['hit_frames'])
            self.assertEqual(len(filenames), 2 * 3 * 2)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(visual.call_count, 8)  # Four frames once on each side, not per question.
        self.assertEqual([q['question_index'] for q in result['questions']], [1, 0, None])
        self.assertEqual([q['question'] for q in result['questions']], ['Second question?', 'What happened?', 'Custom question?'])
        for run in result['runs'].values():
            self.assertEqual([a['question_id'] for a in run['answers']], [1, 2, 3])
            self.assertEqual(run['answer'], run['answers'][0])
            stats = run['retrieval_stats']
            self.assertEqual(stats['question_count'], 3)
            self.assertEqual(len(stats['frame_hits']), 4)
            for row in stats['frame_hits']:
                self.assertEqual(row['hits'], sum(row['frame_id'] in a['hit_frames'] for a in run['answers']))
            for row in stats['segment_hits']:
                self.assertEqual(row['hits'], sum(bool(set(row['frame_ids']) & set(a['hit_frames'])) for a in run['answers']))
        before, after = result['runs']['before'], result['runs']['after']
        self.assertEqual([f['hits'] for f in before['retrieval_stats']['frame_hits']], [3]*4)
        self.assertEqual([f['segment_id'] for f in before['retrieval_stats']['frame_hits']],
                         [f['segment_id'] for f in after['retrieval_stats']['frame_hits']])
        for frame in after['timeline'][-1]['frame_states']['frames']:
            if frame['status'] == 'evicted':
                self.assertEqual(after['retrieval_stats']['frame_hits'][frame['frame_id']]['hits'], 0)
        json.dumps(result, allow_nan=False)
        self.assertFalse(hasattr(self.llm.model, '_old_forward'))

    def test_cancel_between_questions_restores_model(self):
        def progress(stage, message, fraction):
            if '回答问题 2/' in message:
                raise Cancelled('cancel between questions')
        with self.assertRaises(Cancelled):
            compare(self.observer, list(range(4)), self.frames, self.record,
                    dict(self.params, custom_questions=['Another?']), progress, lambda: None)
        self.assertFalse(hasattr(self.llm.model, '_old_forward'))

    @torch.inference_mode()
    def test_paired_comparison_reuses_one_model_and_restores_observation(self):
        decoder = self.llm.model
        native = decoder(torch.tensor([[1, 2, 3]]), use_cache=False).last_hidden_state.clone()
        with patch('model.suprkv.onevision.LlavaOnevisionForConditionalGeneration.from_pretrained',
                   side_effect=AssertionError('Must reuse the Observation model')):
            result = compare(self.observer, list(range(4)), self.frames, self.record, self.params,
                             lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['method']['model_instances'], 1)
        before, after = result['runs']['before'], result['runs']['after']
        self.assertEqual(before['cache']['counts']['compressions'], 0)
        self.assertEqual(before['cache']['counts']['scoring_failures'], 0)
        self.assertLessEqual(after['cache']['persistent_bytes'], after['cache']['budget_bytes'])
        self.assertGreater(after['cache']['counts']['compressions'], 0)
        self.assertGreater(result['memory']['persistent_kv']['saved_bytes'], 0)
        self.assertIsNone(result['memory']['cuda_peak']['saved_bytes'])
        self.assertEqual(len(before['timeline']), 5)
        self.assertEqual(len(after['timeline']), 5)
        for run in (before, after):
            self.assertGreaterEqual(run['reporting_seconds'], 0)
            for point in run['timeline']:
                snapshot = point['frame_states']
                self.assertEqual(len(snapshot['frames']), point['frame_index']+1)
                self.assertEqual(snapshot['layer_count'], 2)
                for frame in snapshot['frames']:
                    if frame['status'] == 'evicted':
                        self.assertIsNone(frame['counts'])
                    else:
                        self.assertEqual(len(frame['counts']), 2)
                        self.assertTrue(all(0 <= sum(row) <= 196 for row in frame['counts']))
                        if frame['protected']:
                            self.assertEqual(frame['counts'], [[196, 0, 0, 0]]*2)
        baseline = before['timeline'][-1]['frame_states']
        self.assertTrue(all(frame['counts'] == [[196, 0, 0, 0]]*2 for frame in baseline['frames']))

        self.assertIn('quantization', after['timings'])
        self.assertNotIn('summary_generation', before['timings'])
        self.assertEqual(before['answer']['hit_frames'], [0, 1, 2, 3])
        self.assertFalse(hasattr(decoder, '_old_forward'))
        self.assertFalse(hasattr(decoder, 'position_bias'))
        self.assertFalse(hasattr(decoder.layers[0].self_attn, '_streaming_n_local'))
        torch.testing.assert_close(decoder(torch.tensor([[1, 2, 3]]), use_cache=False).last_hidden_state, native)

    @torch.inference_mode()
    def test_offload_applies_only_to_compressed_pass_and_is_reported(self):
        result = compare(self.observer, list(range(4)), self.frames, self.record,
                         dict(self.params, offload_enabled=True), lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'complete', result['runs'])
        self.assertTrue(result['config']['offload_enabled'])
        self.assertTrue(result['method']['offload'])
        before, after = result['runs']['before'], result['runs']['after']
        self.assertFalse(before['cache']['offload_enabled'])
        self.assertTrue(after['cache']['offload_enabled'])
        self.assertTrue(all(point['offload_enabled'] for point in after['timeline']))
        self.assertFalse(any(point['offload_enabled'] for point in before['timeline']))
        self.assertEqual(result['memory']['cpu_offloaded']['after_bytes'], after['cache']['offloaded_tensor_bytes'])

    @torch.inference_mode()
    def test_live_snapshots_preserve_segments_and_match_final_timeline(self):
        captured = {'before': [], 'after': []}
        def publish(side, point):
            captured[side].append(json.loads(json.dumps(point)))
        result = compare(self.observer, list(range(4)), self.frames, self.record, self.params,
                         lambda *_: None, lambda: None, on_snapshot=publish)['compression_experiment']
        self.assertEqual(result['status'], 'complete')
        for side in ('before', 'after'):
            self.assertEqual(captured[side], result['runs'][side]['timeline'])
        self.assertTrue(all(frame['segment_id'] is None for p in captured['before'] for frame in p['frame_states']['frames']))
        known = {}
        for point in captured['after']:
            for frame in point['frame_states']['frames']:
                self.assertIsInstance(frame['segment_id'], int)
                if frame['frame_id'] in known:
                    self.assertEqual(frame['segment_id'], known[frame['frame_id']])
                known[frame['frame_id']] = frame['segment_id']
        self.assertGreaterEqual(len(set(known.values())), 2)
        self.assertEqual(len(captured['after'][0]['frame_states']['frames']), 1)

    def test_cancel_from_live_snapshot_restores_native_model(self):
        def publish(side, point):
            if side == 'after':
                raise Cancelled('cancel live update')
        with self.assertRaises(Cancelled):
            compare(self.observer, list(range(4)), self.frames, self.record, self.params,
                    lambda *_: None, lambda: None, on_snapshot=publish)
        self.assertFalse(hasattr(self.llm.model, '_old_forward'))

    @torch.inference_mode()
    def test_no_pruning_preserves_answers_and_accounts_for_per_head_indices(self):
        result = compare(self.observer, list(range(4)), self.frames, self.record,
                         dict(self.params, compression_budget_tokens=10000, compression_granularity="head"), lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['runs']['after']['cache']['counts']['compressions'], 0)
        states = result['runs']['after']['timeline'][-1]['frame_states']
        # Uncompressed baseline shares one canonical arange(tokens_per_frame) across all
        # (frame, layer) slots, whereas classified head-mode stores distinct per-head int32 indices.
        extra_indices = (len(states['frames']) * sum(states['kv_heads']) - 1) * states['tokens_per_frame'] * 4
        self.assertEqual(result['memory']['persistent_kv']['saved_bytes'], -extra_indices)
        self.assertEqual(result['runs']['before']['answer']['answer'], result['runs']['after']['answer']['answer'])

    @torch.inference_mode()
    def test_default_original_flow_keeps_shared_indices_and_equal_payload(self):
        result = compare(self.observer, list(range(4)), self.frames, self.record,
                         dict(self.params, compression_budget_tokens=10000,
                              compression_granularity='layer', scoring_strategy='summary',
                              scoring_scope='segment', rate_policy='legacy'),
                         lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['config']['compression_granularity'], 'layer')
        self.assertEqual(result['runs']['after']['cache']['compression_granularity'], 'layer')
        states = result['runs']['after']['timeline'][-1]['frame_states']
        # Baseline shares one canonical arange(tokens_per_frame); classified layer-mode holds per-(frame, layer) partitions.
        extra_indices = (len(states['frames']) * states['layer_count'] - 1) * states['tokens_per_frame'] * 4
        self.assertEqual(result['memory']['persistent_kv']['saved_bytes'], -extra_indices)
        self.assertEqual(result['runs']['before']['answer']['answer'], result['runs']['after']['answer']['answer'])

    @torch.inference_mode()
    def test_headwise_paired_run_prunes_with_both_scoring_strategies_and_live_snapshots(self):
        for strategy in ('summary', 'frame_mean_query'):
            captured = {'before': [], 'after': []}
            messages = []
            def publish(side, point):
                captured[side].append(json.loads(json.dumps(point)))
            result = compare(self.observer, list(range(4)), self.frames, self.record,
                             dict(self.params, compression_granularity='head', scoring_strategy=strategy,
                                  scoring_scope='frame' if strategy == 'frame_mean_query' else 'segment'),
                             lambda stage, message, fraction: messages.append(message), lambda: None,
                             on_snapshot=publish)['compression_experiment']
            self.assertEqual(result['status'], 'complete', result['runs'])
            self.assertEqual(result['config']['compression_granularity'], 'head')
            self.assertEqual(result['method']['compression_granularity'], 'head')
            before, after = result['runs']['before'], result['runs']['after']
            self.assertFalse(before['compression_enabled'])
            self.assertTrue(after['compression_enabled'])
            self.assertEqual(before['compression_granularity'], 'layer')
            self.assertEqual(before['cache']['compression_granularity'], 'layer')
            self.assertEqual(before['cache']['counts']['compressions'], 0)
            self.assertEqual(after['compression_granularity'], 'head')
            self.assertEqual(after['cache']['compression_granularity'], 'head')
            self.assertEqual(after['cache']['counts']['scoring_failures'], 0)
            if strategy == 'frame_mean_query':
                self.assertEqual(after['model_stats']['scoring_scope'], 'frame')
                self.assertEqual(len(after['commits']), len(self.frames))
                self.assertTrue(all(c['trigger'] == 'frame_batch_commit' for c in after['commits']))
                self.assertFalse(next(s['enabled'] for s in result['stages'] if s['id'] == 'segmentation'))
            self.assertGreater(after['cache']['counts']['dropped_low_frames'], 0)
            self.assertLessEqual(after['cache']['persistent_bytes'], after['cache']['budget_bytes'])
            self.assertGreater(result['memory']['persistent_kv']['saved_bytes'], 0)
            self.assertTrue(any('压缩后 · 逐 KV head' in message for message in messages))
            for side, run in (('before', before), ('after', after)):
                self.assertEqual(captured[side], run['timeline'])
                for point in run['timeline']:
                    self.assertEqual(point['compression_enabled'], side == 'after')
                    self.assertEqual(point['compression_granularity'], 'head' if side == 'after' else 'layer')
                    for frame in point['frame_states']['frames']:
                        if frame['status'] == 'evicted':
                            continue
                        for mean, heads in zip(frame['counts'], frame['head_counts']):
                            self.assertEqual(mean, [sum(h[b] for h in heads)/len(heads) for b in range(4)])
                            if side == 'before' or frame['protected']:
                                self.assertTrue(all(h == [196, 0, 0, 0] for h in heads))
            retained = after['timeline'][-1]['frame_states']['frames']
            self.assertTrue(any(len({sum(h) for h in heads}) > 1
                                for frame in retained if frame['head_counts'] is not None
                                for heads in frame['head_counts']))
            self.assertTrue(before['answer']['answer'])
            self.assertTrue(after['answer']['answer'])
            self.assertFalse(hasattr(self.llm.model, '_old_forward'))
            json.dumps(result, allow_nan=False)

    def test_invalid_budget_is_reported_per_side_and_restores_model(self):
        result = compare(self.observer, list(range(4)), self.frames, self.record,
                         dict(self.params, compression_budget_tokens=1), lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['memory'], {})
        self.assertEqual(result['runs']['after']['status'], 'failed')
        self.assertIn('cannot hold', result['runs']['after']['error'])
        self.assertFalse(hasattr(self.llm.model, '_old_forward'))
        self.assertIsNone(result['stages'][0]['after_seconds'])
        json.dumps(result, allow_nan=False)

    def test_cancellation_restores_model_and_does_not_return_partial_success(self):
        def cancel_on_frame(stage, message, fraction):
            if stage == 'compression_after':
                raise Cancelled('test cancel')
        with self.assertRaises(Cancelled):
            compare(self.observer, list(range(4)), self.frames, self.record, self.params,
                    cancel_on_frame, lambda: None)
        self.assertFalse(hasattr(self.llm.model, '_old_forward'))
        self.assertFalse(hasattr(self.llm.model, 'position_bias'))

    @torch.inference_mode()
    def test_headwise_pyramid_diagnostics_retrieval_details_and_delta_timeline(self):
        from model.suprkv.cache import StreamingKVCache
        seen_head_activations = []
        orig_record = StreamingKVCache.record_activation
        def spy_record(cache_self, question_id, frame_ids, *, head_activations=None):
            seen_head_activations.append(head_activations)
            return orig_record(cache_self, question_id, frame_ids, head_activations=head_activations)

        params = dict(
            self.params,
            compression_granularity='head',
            scoring_strategy='frame_mean_query',
            scoring_scope='frame',
            frame_score_batch_size=1,
            compression_budget_tokens=600,
            qa_budget_tokens=600,
            qa_decay=0.85,
            distortion_exponent=1.5,
            novelty_clamp=3.0,
            novelty_power=0.5,
            observe_head_retrieval=True,
            timeline_delta=True,
        )
        with tempfile.TemporaryDirectory() as directory, patch.object(StreamingKVCache, 'record_activation', spy_record):
            result = compare(self.observer, list(range(4)), self.frames, self.record, params,
                             lambda *_: None, lambda: None, artifact_dir=Path(directory))['compression_experiment']
            self.assertEqual(result['status'], 'complete', result['runs'])
            self.assertEqual(result['config']['qa_budget_tokens'], 600)
            self.assertAlmostEqual(result['config']['qa_decay'], 0.85)
            self.assertAlmostEqual(result['config']['distortion_exponent'], 1.5)
            self.assertAlmostEqual(result['config']['novelty_clamp'], 3.0)
            self.assertAlmostEqual(result['config']['novelty_power'], 0.5)
            self.assertTrue(seen_head_activations and all(act is not None for act in seen_head_activations))
            after = result['runs']['after']
            self.assertIn('encoding_prefix_working', result['memory'])
            stage_ids = {s['id'] for s in result['stages']}
            self.assertTrue({'encoding_prefix', 'budget_planning', 'head_budget_update'} <= stage_ids)
            self.assertIn('encoding_prefix', after['timings'])
            self.assertIn('head_rate_diagnostics', after)
            diag = after['head_rate_diagnostics']
            self.assertEqual(diag['num_layers'], 2)
            self.assertEqual(diag['kv_heads'], [2, 2])
            self.assertEqual(diag['config']['distortion_exponent'], 1.5)
            self.assertEqual(len(diag['layer_head_summary']), 2)
            # Verify per-head retrieval artifact records actual selected_by_head & token counts.
            trace = after['answer']['head_retrieval']
            self.assertEqual(trace['qa_budget_tokens'], 600)
            layer0 = json.loads((Path(directory) / trace['layer_files'][0]).read_text())
            self.assertEqual(layer0['retrieval_mode'], 'per_head_budget')
            self.assertEqual(len(layer0['selected_by_head']), 2)
            self.assertEqual(layer0['budget_tokens'], 600)
            self.assertIn('head_token_counts', layer0)
            # Verify delta-encoded timeline expands cleanly and matches full run.
            self.assertIn('frame_states', after['timeline'][0])
            self.assertIn('frame_states_delta', after['timeline'][1])
            self.assertIn('frame_states', after['timeline'][-1])
            expanded = expand_timeline_frame_states(after['timeline'])
            self.assertEqual(len(expanded), len(after['timeline']))
            self.assertEqual(expanded[-1], after['timeline'][-1]['frame_states'])
            self.assertEqual(len(expanded[1]['frames']), 2)
            json.dumps(result, allow_nan=False)

    @torch.inference_mode()
    def test_info_nucleus_and_info_bottleneck_paired_run_and_diagnostics(self):
        params = dict(
            self.params,
            compression_granularity='head',
            scoring_strategy='frame_info_nucleus',
            scoring_scope='frame',
            rate_policy='info_bottleneck',
            compression_budget_tokens=600,
            qa_budget_tokens=600,
        )
        result = compare(self.observer, list(range(4)), self.frames, self.record, params,
                         lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(result['status'], 'complete', result['runs'])
        self.assertEqual(result['config']['scoring_strategy'], 'frame_info_nucleus')
        self.assertEqual(result['config']['rate_policy'], 'info_bottleneck')
        self.assertEqual(result['method']['scoring_strategy'], 'frame_info_nucleus')
        self.assertEqual(result['method']['rate_policy'], 'info_bottleneck')
        self.assertEqual(result['method']['compression_score'], 'value_innovation_scheffe')
        before, after = result['runs']['before'], result['runs']['after']
        self.assertEqual(before['cache']['counts']['compressions'], 0)
        self.assertTrue(all(p['rate_policy'] == 'legacy' for p in before['timeline']))
        self.assertTrue(all(p['rate_policy'] == 'info_bottleneck' and p['scoring_strategy'] == 'frame_info_nucleus'
                            for p in after['timeline']))
        self.assertEqual(after['cache']['counts']['scoring_failures'], 0)
        self.assertLessEqual(after['cache']['persistent_bytes'], after['cache']['budget_bytes'])
        diag = after['head_rate_diagnostics']
        self.assertEqual(diag['config']['rate_policy'], 'info_bottleneck')
        self.assertIn('hull_skips', diag)
        head0 = diag['layer_head_summary'][0][0]
        self.assertIn('mean_prefix_surprise', head0)
        self.assertIn('mean_val_energy', head0)
        frame0 = diag['frames'][0]
        self.assertIn('prefix_surprise', frame0)
        self.assertIn('val_energy', frame0)
        json.dumps(result, allow_nan=False)

        # Verify segment-scoped layer-granularity frame_info_nucleus works independently of info_bottleneck.
        seg_layer = compare(self.observer, list(range(4)), self.frames, self.record,
                            dict(self.params, compression_granularity='layer',
                                 scoring_strategy='frame_info_nucleus', scoring_scope='segment',
                                 rate_policy='legacy'),
                            lambda *_: None, lambda: None)['compression_experiment']
        self.assertEqual(seg_layer['status'], 'complete', seg_layer['runs'])
        self.assertEqual(seg_layer['method']['rate_policy'], 'legacy')
        self.assertEqual(seg_layer['method']['compression_score'], 'value_innovation_scheffe')
        self.assertEqual(seg_layer['runs']['after']['cache']['counts']['scoring_failures'], 0)
        self.assertFalse(hasattr(self.llm.model, '_old_forward'))
        json.dumps(seg_layer, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
