import torch


class Pipeline(torch.nn.Module):
    def __init__(self, extractor: torch.nn.Module, matcher: torch.nn.Module):
        super().__init__()
        self.extractor = extractor
        self.matcher = matcher

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        _, _, h, w = images.shape
        # Extract keypoints and features
        keypoints, scores, descriptors = self.extractor(images)
        # Normalize keypoints
        # if torch.jit.is_tracing():  # type: ignore
        #     size = torch.stack([w, h]).to(device=keypoints.device)  # type: ignore
        # else:
        size = torch.tensor([w, h], device=keypoints.device)
        keypoints = keypoints.reshape(2, self.extractor.top_k, 2)
        normalized_keypoints = 2 * keypoints / size - 1
        # Match keypoints
        matches, mscores = self.matcher(normalized_keypoints, descriptors.reshape(2, self.extractor.top_k, descriptors.shape[-1]))
        # 数据类型转化为fp32
        keypoints = keypoints.to(torch.int64)
        # matches = matches.float()
        return keypoints, matches, mscores