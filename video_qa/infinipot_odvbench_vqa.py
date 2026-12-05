import torch

from model.infinipot.video import resize_video
from video_qa.base import work
from video_qa.odvbench_vqa import ODVBenchVQA


class InfiniPotODVBenchVQA(ODVBenchVQA):
    @property
    def max_clip_frames(self):
        limit = min(super().max_clip_frames, self.qa_model.config.max_frames_num)
        factor = getattr(self.qa_model, 'video_loading_options', {}).get('frame_factor', 2)
        return limit // factor * factor

    def encode_window(self, reader, indices, fps):
        options = getattr(self.qa_model, 'video_loading_options', {})
        video = torch.from_numpy(reader.get_batch(indices).asnumpy()).permute(0, 3, 1, 2)
        # Qwen's temporal patches pair frames. Pad with the final visible frame.
        if options.get('frame_factor', 2) == 2 and len(video) % 2:
            video = torch.cat((video, video[-1:]))
        self.qa_model.set_video(resize_video(video) if options.get('resize', True) else video)


if __name__ == '__main__':
    work(InfiniPotODVBenchVQA, method='infinipot')
