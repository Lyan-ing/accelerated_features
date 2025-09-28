import os, sys
# 禁用cuda

from typing import List
from pathlib import Path

import onnx
import torch
import onnxsim
import numpy as np
# from onnxsim import simplify

from modules.xfeat import XFeat
from modules.lighterglue import LighterGlue
from pipeline import Pipeline
# from utils import load_image
from utils import visualize_matches
import typer
import warnings

warnings.filterwarnings("ignore")


ONNX_OPSET_VERSION = 17


def sim(model_path):
    print(f"Simlifying {model_path}")
    onnx_model = onnx.load(model_path)
    model_simp, check = onnxsim.simplify(onnx_model)
    onnx.save(model_simp, model_path)


def parse_input(x):
    if len(x.shape) == 3:
        x = x[None, ...]

    if isinstance(x, np.ndarray):
        x = torch.tensor(x).permute(0,3,1,2)/255

    return x

def build_pipeline(
    xfeat_path=None,
    lighterglue_path=None,
    output_path="xfeat_pipeline_512_v3.onnx",
    input_shape=(2, 3, 512, 512),
    ligherglue_n_layers=6,
    dynamic=True,
    dense=False,
    top_k=512,
    load_img = True,
    export = True,
    fp16 = True
):  
    """=======================build model pipeline===================================="""

    # extractor
    xfeat = XFeat(top_k=top_k, detection_threshold=0.05).eval()
    if dense:
        xfeat.forward = xfeat.detectAndComputeDense

    else:
        xfeat.forward = xfeat.detectAndCompute

    # matcher
    matcher = LighterGlue().eval()

    pipeline = Pipeline(xfeat, matcher)

    import cv2
    import matplotlib.pyplot as plt

    if load_img:

        img0 = cv2.imread('img1left.png', cv2.IMREAD_COLOR)
        # img0 = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
        img1 = cv2.imread('img1right.png', cv2.IMREAD_COLOR)
        # img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
        img0 = cv2.resize(img0, (512, 512))
        img1 = cv2.resize(img1, (512, 512))

        input = torch.cat([parse_input(img0), parse_input(img1)], dim=0)


        keypoints, matches, mscores = pipeline(input)
        print(matches.shape)
    # else:
    #     keypoints, matches, mscores = pipeline(torch.randn(2, 3, 512, 512))


    if export:
        from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference


        # dynamic_axes = {"keypoints": {}}
        dynamic_axes = {}
        # if batch_size == 0:
        #     dynamic_axes["images"][0] = "batch_size"
        #     dynamic_axes["keypoints"][0] = "batch_size"
        # if height == 0:
        #     dynamic_axes["images"][2] = "height"
        # if width == 0:
        #     dynamic_axes["images"][3] = "width"
        dynamic_axes |= {"matches": {0: "num_matches"}, "mscores": {0: "num_matches"}}
        # dynamic_axes |= {"num_keypoints": {}}
        torch.onnx.export(
            pipeline,
            input,      
            output_path,
            input_names=["images"],
            # input_names=["images", "num_keypoints"],
            output_names=["keypoints", "matches", "mscores"],
            opset_version=ONNX_OPSET_VERSION,
            dynamic_axes=dynamic_axes,
        )
        output = Path(output_path)
        onnx.checker.check_model(output)
        onnx.save_model(SymbolicShapeInference.infer_shapes(onnx.load_model(output), auto_merge=True), output)  # type: ignore
        typer.echo(f"Successfully exported model to {output}")
        if fp16:
            from onnxruntime.transformers.float16 import convert_float_to_float16

            typer.echo(
                "Converting to FP16. Warning: This FP16 model should NOT be used for TensorRT. TRT provides its own fp16 option."
            )
            onnx.save_model(convert_float_to_float16(onnx.load_model(output)), output.with_suffix(".fp16.onnx"))

    if load_img:
        m_kpts0, m_kpts1 = keypoints[0][matches[..., 1]].numpy(), keypoints[1][matches[..., 2]].numpy() 
        save_path = 'test'
        num_filtered_matches = len(matches)
        if 1:  # Visualize matches.
            # Visualize.
            # print("> Visualizing matches...")
            viz = visualize_matches(
                img0,
                img1,
                m_kpts0,
                m_kpts1,
                np.eye(num_filtered_matches),
                show_keypoints=True,
                highlight_unmatched=True,
                title=f"{num_filtered_matches} matches",
                line_width=2,
            )
            plt.imsave(f"{save_path}2.jpg", viz)
    # print(res)

def export_onnx(
    xfeat_path=None,
    output_folder="onnx",
    input_shape=(1, 3, 640, 360),
    ligherglue_n_layers=3,
    dynamic=True,
    dense=False,
    top_k=2048,
):
    dummy_input = torch.randn(input_shape, requires_grad=False)
    print(f'img0 shape: {dummy_input.shape}')

    # Models
    print(f'keypoints: {top_k}')
    xfeat = XFeat(weights=xfeat_path, top_k=top_k, detection_threshold=0.05).eval()

    if 1:
        # -----------------
        # Export Extractor
        # -----------------
        dynamic_axes = {
            "keypoints": {0: "num_keypoints"},
            "descriptors": {0: "num_keypoints", 1: "descriptor_dim"},
        }

        if dense:
            output_path = xfeat_path.replace(".pt", "_dense.onnx")
            xfeat.forward = xfeat.detectAndComputeDense
            dynamic_axes.update({"scales": {0: "num_keypoints"}})
            output_names = ["keypoints", "descriptors", "scales"]
        else:
            output_path = xfeat_path.replace(".pt", ".onnx")
            xfeat.forward = xfeat.detectAndCompute
            dynamic_axes.update({"scores": {0: "num_keypoints"}})
            output_names = ["keypoints", "descriptors", "scores"]

        # Add dynamic input
        if dynamic:
            dynamic_axes.update({
                "images": {1: "channel", 2: "height", 3: "width"},
            })
        else:
            print(
                f"WARNING: Exporting without --dynamic implies that the extractor's input image size will be locked to {dummy_input.shape[-2:]}"
            )
            output_path = output_path.replace(
                ".onnx",
                f"_{top_k}_{dummy_input.shape[-2]}x{dummy_input.shape[-1]}.onnx"
            )
            
        output_path = os.path.join(output_folder, os.path.basename(output_path))

        # Export model
        torch.onnx.export(
            xfeat,
            dummy_input,
            output_path,
            verbose=False,
            do_constant_folding=True,
            input_names=["images"],
            output_names=output_names,
            opset_version=ONNX_OPSET_VERSION,
            dynamic_axes=dynamic_axes if dynamic else None,
        )
        sim(output_path)

        # -----------------
        # Export Matching
        # -----------------

        # Simulate keypoints, features
        top_k = 4096 if top_k is None else top_k
        kpts = torch.rand(1, top_k, 2, dtype=torch.float32) * 2 - 1
        print(kpts.shape)
        # sys.exit(0)
        desc = torch.rand(1, top_k, 64, dtype=torch.float32)

        # Dynamic input
        dynamic_axes={
            "kpts0":    {1: "num_keypoints0"},
            "kpts1":    {1: "num_keypoints1"},
            "desc0":    {1: "num_keypoints0"},
            "desc1":    {1: "num_keypoints1"},
            "matches":  {0: "num_matches"},
            "scores":   {0: "num_matches"},
        }

        # if dense:
        #     output_matching_path = os.path.join(os.path.dirname(output_path), "matching_dense.onnx")
        #     xfeat.forward = xfeat.match_star_onnx
        #     dynamic_axes.update({"scales0": {0: "num_kpts0"},})
        #     input_names.append("scales0")
        #     input_values.append(scales)
        # else:
        #     output_matching_path = os.path.join(os.path.dirname(output_path), "matching.onnx")
        #     xfeat.forward = xfeat.match_onnx

        matcher = LighterGlue(n_layers=ligherglue_n_layers).eval()
        output_path = os.path.join(output_folder, f"lighterglue_L{ligherglue_n_layers}.onnx")
        torch.onnx.export(
            matcher,
            (kpts, kpts, desc, desc),
            output_path,
            verbose=False,
            do_constant_folding=True,
            input_names=["kpts0", "kpts1", "desc0", "desc1"],
            output_names=["matches", "scores"],
            opset_version=ONNX_OPSET_VERSION,
            dynamic_axes=dynamic_axes if dynamic else None,
        )
        sim(output_path)



if __name__ == "__main__":
    build_pipeline()

    # export_onnx(
    #     xfeat_path="weights/xfeat.pt",
    #     output_folder="onnx",
    #     input_shape=(1, 3, 1280, 720),
    #     ligherglue_n_layers=3,
    #     dynamic=False,
    #     dense=False,
    #     top_k=2048,
    # )
