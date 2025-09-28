import os
import sys
import argparse
# 设置cuda
import sys
import time
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image
from tqdm import tqdm
import cv2
from copy import deepcopy
import onnxruntime as ort
import torch
torch.set_grad_enabled(False)
from utils import frame2tensor, visualize_matches, parse_input
# from shapely.geometry import Polygon

class LightGlueTest:
    def __init__(self, args):
       # Load models.
        print("> Loading LightGlue...")
        start = time.time()
        # 初始化RKNN对象
        session_options = ort.SessionOptions()
        self.match = ort.InferenceSession(args.match, session_options, args.providers)


        print(f"> \tTook {time.time() - start} seconds.")
        self.matchPoint_threshold = args.matchPoint  # Minimum number of matches to consider a match.
        self.vis = args.vis
        self.inlier_threshold = args.inlier_threshold  # Minimum number of inliers to consider a match after RANSAC.
        self.scale = 1  # 缩放倍数


    def process_one_pair(self, template_path, query_image_path, save_path):
        # template_ = np.array(Image.open(template_path).convert("RGB")) 
        # template_in = frame2tensor(template_)
        template_ =  cv2.imread(template_path, cv2.IMREAD_COLOR) #np.array(Image.open(query_image_path).convert("RGB"))  #
        # template_ = cv2.resize(template_, None, fx=1/self.scale, fy=1/self.scale, interpolation=cv2.INTER_CUBIC)
        template_ = cv2.resize(template_, (512, 512))

        query_image =  cv2.imread(query_image_path, cv2.IMREAD_COLOR) #np.array(Image.open(query_image_path).convert("RGB"))  #
        query_image = cv2.resize(query_image, (512, 512))
        
        # query_image = cv2.resize(query_image, None, fx=1/self.scale, fy=1/self.scale, interpolation=cv2.INTER_CUBIC)

        inp0 = parse_input(template_)
        inp1 = parse_input(query_image)
        inp = torch.cat([inp0, inp1], 0).numpy().astype(np.float32)
        
        # m_kpts0, m_kpts1  = self.match.run(None, {"image0": inp0,"image1": inp1, "num_keypoints": np.array(512, dtype=np.int64)})  # 
        keypoints, matches, mscores  = self.match.run(None, {"images": inp})  # 
        m_kpts0, m_kpts1 = keypoints[0][matches[..., 1]], keypoints[1][matches[..., 2]]
        num_filtered_matches = len(matches)
        print(f"> \tFound {num_filtered_matches} matches.")
        if 1:  # Visualize matches.
            # Visualize.
            # print("> Visualizing matches...")
            viz = visualize_matches(
                template_,
                query_image,
                m_kpts0,
                m_kpts1,
                np.eye(num_filtered_matches),
                show_keypoints=True,
                highlight_unmatched=True,
                title=f"{num_filtered_matches} matches",
                line_width=2,
            )
            plt.imsave(f"{save_path}.jpg", viz)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--match",
        type=str,
        default='/home/user/Public/accelerated_features/xfeat_pipeline_512_v3.onnx',
        required=False,
        help="Path to the LightGlue ONNX model or end-to-end LightGlue pipeline.",
    )


    parser.add_argument( "--scale", default=3, required=False, type=int, help="query_image resize scale")
    parser.add_argument( "--matchPoint", default=30, required=False, type=int, help="matchPoint threshold")
    parser.add_argument( "--inlier_threshold", default=10, required=False, type=int, help="inlier_threshold")
    parser.add_argument( "--vis", action="store_true", help="Whether to visualize the results." )
    return parser.parse_args()


if __name__ == "__main__":

    tt = time.time()
    args = parse_args()
    args.providers = [("CUDAExecutionProvider", {}), ("CPUExecutionProvider", {})]
    test = LightGlueTest(args=args)
    test.process_one_pair('img1left.png', 
                          'img1right.png', 
                          '927_fp32')
    print("Done!")
    print(f"Total time: {time.time() - tt} seconds.")
