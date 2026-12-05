"""Dataset scheduling and scoring, independent of the inference method."""
import os
import argparse
import subprocess
import multiprocessing
import shlex
import re

from video_qa.eval_progress import prediction_run, require_complete, result_directory
from video_qa.sampling import load_samples, nonnegative_int
from video_qa.model_paths import MODEL_PATHS
from video_qa.methods import METHODS, apply_eval_defaults, get_method, validate_arguments


def exec(cmd, sub=False, device=None):
    print(f'exec: {cmd}')
    if not sub:
        if isinstance(cmd, list):
            cmd = shlex.join(cmd)
        subprocess.run(cmd, shell=True, check=True)
    else:
        my_env = os.environ.copy()
        my_env["CUDA_VISIBLE_DEVICES"] = device
        # Replace the multiprocessing child so terminating it also stops inference.
        os.execvpe(cmd[0], cmd, my_env)


def get_eval_settings(args, dataset, anno_path):
    save_dir = get_method(getattr(args, 'method', 'rekv')).result_dir(args, dataset)
    if args.max_samples:
        save_dir += f"/samples_{args.max_samples}"
    # Scoring existing results must not require the source annotations.
    if args.only_eval:
        return args.num_chunks, save_dir
    if args.num_chunks < 1:
        raise ValueError("num_chunks must be positive")
    samples = load_samples(anno_path, args.max_samples, dataset=dataset)
    if not samples:
        raise ValueError(f"No samples found in {anno_path}")
    num_chunks = min(args.num_chunks, len(samples))
    print(f"Selected {len(samples)} video samples across {num_chunks} chunks")
    return num_chunks, save_dir


def worker_gpus(args, num_workers):
    """Resolve GPU IDs in worker order, before starting any inference process."""
    if getattr(args, 'device', None) not in (None, 'cuda', 'cuda:0'):
        raise ValueError('Evaluation workers use cuda:0; select GPUs with --gpus or CUDA_VISIBLE_DEVICES')
    selection = getattr(args, 'gpus', None)
    if selection is None:
        selection = os.environ.get('CUDA_VISIBLE_DEVICES')
    if selection is None:
        return [str(index) for index in range(num_workers)]
    devices = [value.strip() for value in selection.split(',')]
    if any(not re.fullmatch(r'(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)', value)
           for value in devices):
        raise ValueError('GPU list must contain comma-separated GPU indices or GPU/MIG UUIDs')
    if len(devices) < num_workers:
        raise ValueError(f'{num_workers} workers require at least {num_workers} GPU entries; '
                         f'got {len(devices)}. Set --gpus or CUDA_VISIBLE_DEVICES, or reduce --num_chunks')
    return devices[:num_workers]


DATASETS = {
    'mlvu': ('data/mlvu/dev_debug_mc.json', 'offline', 'multiple_choice'),
    'qaego4d': ('data/qaego4d/test_mc.json', 'offline', 'multiple_choice'),
    'egoschema': ('data/egoschema/full.json', 'offline', 'egoschema'),
    'activitynet_qa': ('data/activitynet_qa/test.json', 'offline', 'open_ended'),
    'rvs_ego': ('data/rvs/ego/ego4d_oe.json', 'stream', 'open_ended'),
    'rvs_movie': ('data/rvs/movie/movienet_oe.json', 'stream', 'open_ended'),
    'cgbench': ('data/cgbench/full_mc.json', 'offline', 'multiple_choice'),
    'odvbench': ('data/odvbench/ODVbench.json', 'odvbench', 'odvbench'),
    **{f'streamingbench_{task}': (f'data/streamingbench/question_{task}_streamkv_online.json',
                                  'stream', 'multiple_choice') for task in ('omni', 'real', 'sqa')},
    'streamingbench_proactive': ('data/streamingbench/question_proactive_streamkv_online.json',
                                 'proactive', 'proactive'),
}


def run_workers(command, devices, token):
    processes = []
    try:
        for index, device in enumerate(devices):
            print(f'Worker {index}: GPU {device} -> cuda:0')
            worker = [*command, '--chunk_idx', str(index), '--progress-token', token]
            process = multiprocessing.Process(target=exec, args=(worker, True, device))
            process.start()
            processes.append(process)
        for process in processes:
            process.join()
        if any(process.exitcode != 0 for process in processes):
            raise RuntimeError('Evaluation workers failed. Run with --resume to continue.')
    finally:
        for process in processes:
            if process.exitcode is None:
                process.terminate()
                process.join()


def evaluate(args, dataset):
    anno_path, mode, scorer = DATASETS[dataset]
    method = get_method(getattr(args, 'method', 'rekv'))
    apply_eval_defaults(args, method, dataset)
    num_chunks, save_dir = get_eval_settings(args, dataset, anno_path)
    resume = getattr(args, 'resume', False)
    # Validate a fresh launch before replacing any existing outputs. Completed
    # resumes can go straight to the scorer, including on a machine without GPUs.
    devices = None if args.only_eval or resume else worker_gpus(args, num_chunks)
    with result_directory(save_dir) as directory:
        if args.only_eval:
            require_complete(directory)
        else:
            command = ['python', '-m', method.solver(mode),
                       '--model', args.model,
                       '--sample_fps', str(args.sample_fps),
                       '--save_dir', save_dir, '--anno_path', anno_path,
                       '--debug', str(args.debug), '--max_samples', str(args.max_samples),
                       '--num_chunks', str(num_chunks), *method.worker_arguments(args)]
            with prediction_run(directory, anno_path, command, num_chunks, resume,
                                open_ended=scorer == 'open_ended',
                                report_file='odvbench_metrics.json' if scorer == 'odvbench' else None) as token:
                if token is not None:
                    print(f'Writing predictions to {save_dir}/results.csv', flush=True)
                    run_workers(command, devices or worker_gpus(args, num_chunks), token)
        score_results(save_dir, scorer)


def score_results(save_dir, scorer):
    directory = shlex.quote(save_dir)
    if scorer == 'open_ended':
        exec(f'python video_qa/eval/eval_open_ended.py --pred_path {directory}/results.csv '
             f'--output_dir {directory}/tmp --output_json {directory}/results.json')
    else:
        exec(f'python video_qa/eval/eval_{scorer}.py --save_dir {directory}')


def eval_mlvu(args):
    return evaluate(args, 'mlvu')


def eval_qaego4d(args):
    return evaluate(args, 'qaego4d')


def eval_egoschema(args):
    return evaluate(args, 'egoschema')


def eval_activitynet_qa(args):
    return evaluate(args, 'activitynet_qa')


def eval_rvs_ego(args):
    return evaluate(args, 'rvs_ego')


def eval_rvs_movie(args):
    return evaluate(args, 'rvs_movie')


def eval_cgbench(args):
    return evaluate(args, 'cgbench')


def eval_odvbench(args):
    return evaluate(args, 'odvbench')


def eval_streamingbench_omni(args):
    return evaluate(args, 'streamingbench_omni')


def eval_streamingbench_real(args):
    return evaluate(args, 'streamingbench_real')


def eval_streamingbench_sqa(args):
    return evaluate(args, 'streamingbench_sqa')


def eval_streamingbench_proactive(args):
    return evaluate(args, 'streamingbench_proactive')


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=METHODS, default='rekv')
    parser.add_argument("--model", type=str, default="llava_ov_7b", choices=MODEL_PATHS)
    parser.add_argument("--dataset", type=str, required=True, choices=DATASETS)
    parser.add_argument("--num_chunks", '--num-chunks', type=int, default=1)
    parser.add_argument('--gpus', default=None,
                        help='Comma-separated GPU IDs in worker order, one GPU per worker. '
                             'Defaults to CUDA_VISIBLE_DEVICES, otherwise 0,1,...')
    parser.add_argument("--max_samples", '--max-samples', type=nonnegative_int, default=0,
                        help="Maximum video samples across all chunks; 0 uses the full dataset.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true",
                        help="Continue inference from saved answers in the same result directory.")
    action.add_argument("--only_eval", '--only-eval', action="store_true")
    parser.add_argument("--sample_fps", '--sample-fps', type=float, default=None,
                        help='Sampling FPS: default 1 on ODVBench, otherwise 2 for infinipot and 1 for other methods.')
    parser.add_argument("--debug", type=str, default='false')
    for method in METHODS.values():
        method.add_arguments(parser)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_arguments(args, get_method(args.method))
    except ValueError as error:
        parser.error(str(error))
    func_dic = {
        'mlvu': eval_mlvu,
        'qaego4d': eval_qaego4d,
        'egoschema': eval_egoschema,
        'activitynet_qa': eval_activitynet_qa,
        'rvs_ego': eval_rvs_ego,
        'rvs_movie': eval_rvs_movie,
        'cgbench': eval_cgbench,
        'odvbench': eval_odvbench,
        'streamingbench_omni': eval_streamingbench_omni,
        'streamingbench_real': eval_streamingbench_real,
        'streamingbench_sqa': eval_streamingbench_sqa,
        'streamingbench_proactive': eval_streamingbench_proactive,
    }
    print(f'Execute {args.dataset} evaluation')
    try:
        func_dic[args.dataset](args)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
