import numpy as np
import torch
import cv2
from typing import Optional
from shapely.geometry import Polygon
import torch.nn.functional as F

def rotate_points_back(W, H, points):
    """
    Maps points from the 180-degree rotated image back to the original resized image coordinates.
    
    Parameters:
        W (int): Width of the rotated image.
        H (int): Height of the rotated image.
        points (array-like): Array of points in the rotated image's coordinate system.
        
    Returns:
        numpy.ndarray: Array of points in the original resized image's coordinate system.
    """
    # Ensure points is a numpy array
    points = np.asarray(points, dtype=np.float32)
    # Reshape to (N,2) if necessary
    points = points.reshape(-1, 2)
    # Compute original coordinates
    original_rot_points = np.array([(W - x - 1, H - y - 1) for x, y in points], dtype=int)
    return original_rot_points

def scale_points_up(points, scale_factor):
    """
    Scales points from the resized image to the original image coordinates.
    
    Parameters:
        points (numpy.ndarray): Array of points in the resized image's coordinate system.
        scale_factor (float): Scaling factor to enlarge the coordinates (e.g., 3 for resizing by 1/3).
        
    Returns:
        numpy.ndarray: Array of points in the original image's coordinate system.
    """
    # Scale points and convert to integers
    scaled_points = (points * scale_factor).astype(int)
    return scaled_points

def map_back(W_rot, H_rot, scale_factor, points):
    """
    Maps points from the rotated, resized image back to the original image's coordinate system.
    
    Parameters:
        W_rot (int): Width of the rotated, resized image.
        H_rot (int): Height of the rotated, resized image.
        scale_factor (float): Scaling factor to convert resized coordinates to original coordinates.
        points (array-like): Array of points in the rotated, resized image's coordinate system.
        
    Returns:
        numpy.ndarray: Array of points in the original image's coordinate system.
    """
    # Step 1: Rotate points back to the resized image's coordinate system
    original_rot_points = rotate_points_back(W_rot, H_rot, points)
    # Step 2: Scale points back to the original image's coordinate system
    original_points = scale_points_up(original_rot_points, scale_factor)
    return original_points

# # Example usage in the provided code
# if phi < -90 or phi > 90:
#     # Map the box coordinates back to the original image's coordinate system
#     box_original = map_back(query_image.shape[1], query_image.shape[0], 3, box)
#     # Use box_original to draw on the original image
#     query_with_contour = cv2.polylines(deepcopy(original_image), [box_original], True, (255, 0, 0), 2, cv2.LINE_AA)
#     cv2.imwrite(f"{save_path}_contour.jpg", query_with_contour[..., ::-1])

def compute_min_area_rect(points):
    import cv2
    import numpy as np

    # 假设原始图像的宽度和高度
    W, H = 100, 100

    # 假设原始坐标框的四个顶点坐标
    original_corners = np.array([
        [110, 120],  # 超出图像范围
        [50, 20],
        [50, 80],
        [-10, -20]  # 超出图像范围
    ], dtype=np.float32)

    # 旋转180度后的新坐标
    transformed_corners = np.array([
        [W - x, H - y] for x, y in original_corners
    ], dtype=np.float32)

    # 计算最小面积矩形
    rect = cv2.minAreaRect(transformed_corners)

    # 获取矩形的中心点、宽度和高度、旋转角度
    center, size, angle = rect

    # 确保矩形是水平竖直的，即旋转角度为0度
    # 如果角度不为0度，调整宽度和高度
    if angle != 0:
        width, height = size
        size = (height, width)
        angle = 0

    # 重新计算矩形的顶点坐标
    box = cv2.boxPoints((center, size, angle))
    box = np.int0(box)

    # 打印结果
    print("最小正外接矩形的顶点坐标：")
    print(box)

    # 如果需要绘制矩形，可以使用以下代码
    # image = np.zeros((H, W, 3), dtype=np.uint8)
    # cv2.drawContours(image, [box], 0, (0, 255, 0), 2)
    # cv2.imshow("Rotated Rectangle", image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

def min_rect(points, rotate=False):
    polygon = Polygon(points)
    if rotate:

        # 计算最小外接矩形
        min_rectangle = polygon.minimum_rotated_rectangle

        # 获取最小外接矩形的顶点坐标
        box = min_rectangle.exterior.coords[:-1]# 去掉最后一个重复的点

        return box
    # 计算最小外接矩形的边界框
    min_rectangle_bounds = polygon.bounds

    # 获取最小外接矩形的顶点坐标
    min_rectangle_coords = [(min_rectangle_bounds[0], min_rectangle_bounds[1]),
                            (min_rectangle_bounds[2], min_rectangle_bounds[1]),
                            (min_rectangle_bounds[2], min_rectangle_bounds[3]),
                            (min_rectangle_bounds[0], min_rectangle_bounds[3])]

    return min_rectangle_coords


def clip_points(box, W, H):
    clipped_box = np.clip(box, [0, 0], [W - 1, H - 1])
    # 计算裁剪后的矩形框的宽度和高度
    x_coords = clipped_box[:, 0]
    y_coords = clipped_box[:, 1]
    width = np.max(x_coords) - np.min(x_coords)
    height = np.max(y_coords) - np.min(y_coords)
    
    # 判断裁剪后的矩形框是否宽高大于0
    valid = width > 0 and height > 0

    # 中心点和宽高
    center_x = (np.min(x_coords) + np.max(x_coords)) / 2
    center_y = (np.min(y_coords) + np.max(y_coords)) / 2
    # width = np.max(x_coords) - np.min(x_coords)
    
    return clipped_box, valid, [center_x, center_y, width, height]
    
def rbd(data: dict) -> dict:
    """Remove batch dimension from elements in data"""
    return {
        k: v[0] if isinstance(v, (torch.Tensor, np.ndarray, list)) else v
        for k, v in data.items()
    }

def frame2tensor(image):
    """Normalize the image tensor and reorder the dimensions."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return (image / 255.0).astype(np.float32)[None, None]

def parse_input(x):
    if len(x.shape) == 3:
        x = x[None, ...]

    if isinstance(x, np.ndarray):
        x = torch.tensor(x).permute(0,3,1,2)/255

    return x

def visualize_matches(
    image0: np.ndarray,
    image1: np.ndarray,
    kp0: np.ndarray,
    kp1: np.ndarray,
    match_matrix: np.ndarray,
    match_labels: Optional[np.ndarray] = None,
    show_keypoints: bool = False,
    highlight_unmatched: bool = False,
    title: Optional[str] = None,
    line_width: int = 1,
    circle_radius: int = 4,
    circle_thickness: int = 2,
    rng: Optional['np.random.Generator'] = None,
):
  """Generates visualization of keypoints and matches for two images.

  Stacks image0 and image1 horizontally. In case the two images have different
  heights, scales image1 (and its keypoints) to match image0's height. Note
  that keypoints must be in (x, y) format, NOT (row, col). If match_matrix
  includes unmatched dustbins, the dustbins will be removed before visualizing
  matches.

  Args:
    image0: (H, W, 3) array containing image0 contents.
    image1: (H, W, 3) array containing image1 contents.
    kp0: (N, 2) array where each row represents (x, y) coordinates of keypoints
      in image0.
    kp1: (M, 2) array, where each row represents (x, y) coordinates of keypoints
      in image1.
    match_matrix: (N, M) binary array, where values are non-zero for keypoint
      indices making up a match.
    match_labels: (N, M) binary array, where values are non-zero for keypoint
      indices making up a ground-truth match. When None, matches from
      'match_matrix' are colored randomly. Otherwise, matches from
      'match_matrix' are colored according to accuracy (compared to labels).
    show_keypoints: if True, all image0 and image1 keypoints (including
      unmatched ones) are visualized.
    highlight_unmatched: if True, highlights unmatched keypoints in blue.
    title: if not None, adds title text to top left of visualization.
    line_width: width of correspondence line, in pixels.
    circle_radius: radius of keypoint circles, if visualized.
    circle_thickness: thickness of keypoint circles, if visualized.
    rng: np random number generator to generate the line colors.

  Returns:
    Numpy array of image0 and image1 side-by-side, with lines between matches
    according to match_matrix. If show_keypoints is True, keypoints from both
    images are also visualized.
  """
  # initialize RNG
  if rng is None:
    rng = np.random.default_rng()

  # Make copy of input param that may be modified in this function.
  kp1 = np.copy(kp1)

  # Detect unmatched dustbins.
  has_unmatched_dustbins = (match_matrix.shape[0] == kp0.shape[0] + 1) and (
      match_matrix.shape[1] == kp1.shape[0] + 1
  )

  # If necessary, resize image1 so that the pair can be stacked horizontally.
  height0 = image0.shape[0]
  height1 = image1.shape[0]
  if height0 != height1:
    scale_factor = height0 / height1
    if scale_factor <= 1.0:
      interp_method = cv2.INTER_AREA
    else:
      interp_method = cv2.INTER_LINEAR
    new_dim1 = (int(image1.shape[1] * scale_factor), height0)
    image1 = cv2.resize(image1, new_dim1, interpolation=interp_method)
    kp1 = kp1 * scale_factor

  # Create side-by-side image and add lines for all matches.
  viz = cv2.hconcat([image0, image1])
  w0 = image0.shape[1]
  matches = np.argwhere(
      match_matrix[:-1, :-1] if has_unmatched_dustbins else match_matrix
  )
  for match in matches:
    pt0 = (int(kp0[match[0], 0]), int(kp0[match[0], 1]))
    pt1 = (int(kp1[match[1], 0] + w0), int(kp1[match[1], 1]))
    if match_labels is None:
      color = tuple(rng.integers(0, 255, size=3).tolist())
    else:
      if match_labels[match[0], match[1]]:
        color = (0, 255, 0)
      else:
        color = (255, 0, 0)
    cv2.line(viz, pt0, pt1, color, line_width)

  # Optionally, add circles to output image to represent each keypoint.
  if show_keypoints:
    for i in range(np.shape(kp0)[0]):
      kp = kp0[i, :]
      if highlight_unmatched and has_unmatched_dustbins and match_matrix[i, -1]:
        cv2.circle(
            viz,
            tuple(kp.astype(np.int32).tolist()),
            circle_radius,
            (255, 0, 0),
            circle_thickness,
        )
      else:
        cv2.circle(
            viz,
            tuple(kp.astype(np.int32).tolist()),
            circle_radius,
            (0, 0, 255),
            circle_thickness,
        )
    for j in range(np.shape(kp1)[0]):
      kp = kp1[j, :]
      kp[0] += w0
      if highlight_unmatched and has_unmatched_dustbins and match_matrix[-1, j]:
        cv2.circle(
            viz,
            tuple(kp.astype(np.int32).tolist()),
            circle_radius,
            (255, 0, 0),
            circle_thickness,
        )
      else:
        cv2.circle(
            viz,
            tuple(kp.astype(np.int32).tolist()),
            circle_radius,
            (0, 0, 255),
            circle_thickness,
        )
  if title is not None:
    viz = cv2.putText(
        viz,
        title,
        (5, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
  return viz


def filter_matches(scores, threshold: float):
    """obtain matches from a log assignment matrix [BxNxN]"""
    scores = torch.tensor(scores)
    max0 = torch.topk(scores, k=1, dim=2, sorted=False)  # scores.max(2)
    max1 = torch.topk(scores, k=1, dim=1, sorted=False)  # scores.max(1)
    m0, m1 = max0.indices[:, :, 0], max1.indices[:, 0, :]

    indices = torch.arange(m0.shape[1], device=m0.device).expand_as(m0)
    mutual = indices == m1.gather(1, m0)
    mscores = max0.values[:, :, 0].exp()
    valid = mscores > threshold

    b_idx, m0_idx = torch.where(valid & mutual)
    m1_idx = m0[b_idx, m0_idx]
    matches = torch.concat([b_idx[:, None], m0_idx[:, None], m1_idx[:, None]], 1)
    mscores = mscores[b_idx, m0_idx]
    return matches, mscores


def get_topk(scores, top_descriptors, num_keypoints=2048):
      scores = torch.tensor(scores)
      top_descriptors = torch.tensor(top_descriptors)
      b, h, w = scores.shape  # C == 64
      s = 8  # scale factor (constant)
      h = h //8
      w = w //8
      top_scores, top_indices = scores.reshape(b, h * s * w * s).topk(num_keypoints)
      if torch.jit.is_tracing():  # type: ignore
          one = torch.tensor(1)  # Always constant, safe to ignore warning.
          top_indices = top_indices.unsqueeze(2).floor_divide(
              torch.stack([w * s, one]).to(device=top_indices.device)  # type: ignore
          ) % torch.stack([h * s, w * s]).to(device=top_indices.device)  # type: ignore
      else:
          top_indices = top_indices.unsqueeze(2).floor_divide(
              torch.tensor([w * s, 1], device=top_indices.device)
          ) % torch.tensor([h * s, w * s], device=top_indices.device)
      top_keypoints = top_indices.flip(2)


      if torch.jit.is_tracing():  # type: ignore
            divisor = torch.stack([w, h]) * s - s / 2 - 0.5  # type: ignore
            divisor = divisor.to(device=scores.device)
      else:
          divisor = torch.tensor([w, h], device=scores.device) * s - s / 2 - 0.5
      normalized_keypoints = 2 * (top_keypoints - (s / 2 - 0.5)) / divisor - 1
      top_descriptors = F.grid_sample(
          top_descriptors, normalized_keypoints[:, None], mode="bilinear", align_corners=True
      ).reshape(b, 256, num_keypoints)
      top_descriptors = F.normalize(top_descriptors, p=2, dim=1).permute(0, 2, 1)

      return (
            top_keypoints,  # (B, N, 2) with <X, Y>
            top_scores,  # (B, N)
            top_descriptors,  # (B, N, descriptor_dim)
        )


def sigmoid_log_double_softmax(similarities: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """create the log assignment matrix from logits and similarity"""
    similarities = torch.tensor(similarities)
    z = torch.tensor(z)
    certainties = F.logsigmoid(z[0::2]) + F.logsigmoid(z[1::2]).transpose(1, 2)
    scores0 = F.log_softmax(similarities, 2)
    scores1 = F.log_softmax(similarities, 1)
    scores = scores0 + scores1 + certainties
    return scores