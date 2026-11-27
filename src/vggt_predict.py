import numpy as np
import torch
from vggt_omega.utils.pose_enc import encoding_to_camera
from src.geometry_utils import predictions_to_pcd


def unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic):
    depth = depth_map[..., 0]
    num_frames, height, width = depth.shape

    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack(
        [
            (x - cx) / fx * depth,
            (y - cy) / fy * depth,
            depth,
        ],
        axis=-1,
    )

    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


def vggt_predict(images, model):
    '''
    Predict depth maps and camera poses for a sequence of input frames using VGGT-Omega.
    Args:
        images: loaded frames from utils.load_video_frames
    Returns:
        A dictionary containing:
        - point_cloud_data: a trimesh.PointCloud object representing the predicted point cloud
        - colors: numpy array of shape (S, H, W, 3)
        - depths: numpy array of shape (S, H, W)
        - extrinsics: numpy array of shape (S, 4, 4)
        - world_points: numpy array of shape (S, H, W, 3)
        - world_points_conf: numpy array of shape (S, H, W)
        - intrinsic: numpy array of shape (3, 3)
    '''
    with torch.inference_mode():
        predictions = model(images)

    extrinsic, intrinsic = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    predictions_np = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
            if value.shape[0] == 1:
                value = value[0]
            predictions_np[key] = value
    predictions_np['pose_enc_list'] = None

    # Generate world points from depth map
    predictions_np["world_points_from_depth"] = unproject_depth_map_to_point_map(
        predictions_np["depth"],
        predictions_np["extrinsic"],
        predictions_np["intrinsic"],
    )

    point_cloud_data = predictions_to_pcd(
            predictions_np,
            conf_thres=50.0,
            filter_by_frames="All",
            mask_black_bg=False,
            mask_white_bg=False,
            prediction_mode="Depthmap and Camera Branch",
        )

    colors = (predictions_np['images'].transpose(0, 2, 3, 1) * 255).astype(np.uint8)
    depths = predictions_np['depth'].squeeze(-1)
    extrinsics = np.pad(predictions_np['extrinsic'], ((0, 0), (0, 1), (0, 0)), mode='constant', constant_values=0)
    extrinsics[:, 3, 3] = 1
    world_points = predictions_np['world_points_from_depth'].copy()
    world_points_conf = predictions_np['depth_conf'].copy()
    if world_points_conf.ndim == 4 and world_points_conf.shape[-1] == 1:
        world_points_conf = world_points_conf.squeeze(-1)
    intrinsic = np.mean(predictions_np['intrinsic'], axis=0)

    return {
        "point_cloud_data": point_cloud_data,
        "colors": colors,
        "depths": depths,
        "extrinsics": extrinsics,
        "world_points": world_points,
        "world_points_conf": world_points_conf,
        "intrinsic": intrinsic,
        "intrinsics": predictions_np['intrinsic'],
    }
