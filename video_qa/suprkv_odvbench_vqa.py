from video_qa.base import work
from video_qa.methods.lifecycle import SuPrKVLifecycle
from video_qa.odvbench_vqa import ODVBenchVQA


class SuPrKVODVBenchVQA(SuPrKVLifecycle, ODVBenchVQA):
    # ODVBench questions have independent video and retrieval state.
    replay_answer_prefix = False

    def finish_video(self, video_sample):
        stats = super().finish_video(video_sample)
        stats['question_id'] = video_sample['conversations'][-1]['question_id']
        return stats


if __name__ == '__main__':
    work(SuPrKVODVBenchVQA, method='suprkv')
