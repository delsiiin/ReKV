"""Annotation, inference mode and scorer for each evaluation dataset."""

DATASETS = {
    'mlvu': ('data/mlvu/dev_debug_mc.json', 'offline', 'multiple_choice'),
    'qaego4d': ('data/qaego4d/test_mc.json', 'offline', 'multiple_choice'),
    'egoschema': ('data/egoschema/full.json', 'offline', 'egoschema'),
    'activitynet_qa': ('data/activitynet_qa/test.json', 'offline', 'open_ended'),
    'rvs_ego': ('data/rvs/ego/ego4d_oe.json', 'stream', 'open_ended'),
    'rvs_movie': ('data/rvs/movie/movienet_oe.json', 'stream', 'open_ended'),
    'cgbench': ('data/cgbench/full_mc.json', 'offline', 'multiple_choice'),
    'odvbench': ('data/odvbench/ODVbench.json', 'odvbench', 'odvbench'),
    'ovobench': ('data/ovobench/ovo_bench_new.json', 'ovobench', 'ovobench'),
    **{f'streamingbench_{task}': (f'data/streamingbench/question_{task}_streamkv_online.json',
                                  'stream', 'multiple_choice') for task in ('omni', 'real', 'sqa')},
    'streamingbench_proactive': ('data/streamingbench/question_proactive_streamkv_online.json',
                                 'proactive', 'proactive'),
}
