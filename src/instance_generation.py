import numpy as np
import torch
import os
import multiprocessing as mp
import importlib.util
import traceback
from queue import Empty
from pathlib import Path
from pytorch3d.transforms import quaternion_to_matrix
from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

def generate_3d_asset(image, mask, pointmap, extrinsic, inference):
    '''
    3D asset generation for a single object instance using sam3d. 
    Args:
        image: (H, W, 3) numpy array, RGB image of the scene
        mask: (H, W) numpy array, binary mask of the object instance
        pointmap: (H, W, 3) numpy array, world coordinates of each pixel in the image
        extrinsic: (4, 4) numpy array, camera extrinsic matrix for the image
        inference: sam3d inference object
    Returns:    A dictionary containing:
        - mesh: A trimesh object representing the reconstructed 3D mesh of the object instance in object coordinate system
        - T: the transformation matrix to align the mesh to the world coordinate system
    '''
    H, W = pointmap.shape[:2]
    points_world_flat = pointmap.reshape(-1, 3)  # shape: (H*W, 3)
    ones = np.ones((points_world_flat.shape[0], 1))
    points_world_hom = np.hstack([points_world_flat, ones])  # (N, 4)

    # vggt format to sam3d format
    points_cam_hom = (np.array([[-1, 0, 0, 0],[0, -1, 0, 0],[0, 0, 1, 0],[0, 0, 0, 1]]) @ extrinsic @ points_world_hom.T).T  # (N, 4)
    points_cam_flat = points_cam_hom[:, :3]
    point_map_camera = torch.from_numpy(points_cam_flat).reshape(H, W, 3).to(torch.float32)
    point_map_camera = point_map_camera.contiguous()
    output = inference(image, mask, seed=42, pointmap=point_map_camera)
    original_mesh = output["glb"]

    # get the transformation matrix. The transformation is z-up.
    R_l2c = quaternion_to_matrix(output["rotation"])
    l2c_transform = compose_transform(
        scale=output["scale"],
        rotation=R_l2c,
        translation=output["translation"],
    )
    matrix_l2c = l2c_transform.get_matrix()[0].transpose(0, 1).detach().cpu().numpy()
    matrix_y2z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
    matrix_adjust = np.diag([-1, -1, 1, 1])
    matrix_ext_inv = np.linalg.inv(extrinsic)
    final_transform = matrix_ext_inv @ matrix_adjust @ matrix_l2c @ matrix_y2z

    return {
        "original_mesh": original_mesh,
        "T": final_transform
    }


def _generate_3d_asset_worker(queue, image, mask, pointmap, extrinsic, config_file, compile_model):
    try:
        _install_offline_torch_hub()
        repo_root = Path(__file__).resolve().parents[1]
        import sys

        if str(repo_root) not in sys.path:
            sys.path.append(str(repo_root))

        inference_file = repo_root / "sam-3d-objects" / "notebook" / "inference.py"
        spec = importlib.util.spec_from_file_location("sam3d_notebook_inference", inference_file)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load inference module from {inference_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        Inference = module.Inference

        inference = Inference(config_file=config_file, compile=compile_model)
        result = generate_3d_asset(image, mask, pointmap, extrinsic, inference)
        queue.put((True, result))
    except Exception:
        queue.put((False, traceback.format_exc()))


def _install_offline_torch_hub():
    """Prefer cached torch.hub repos over the default-branch network probe.

    torch.hub._parse_repo_info() requests
    https://github.com/<owner>/<repo>/tree/main/ whenever repo_or_dir has no
    explicit ref, even when the repo is already cached. On this workstation
    that request can hang or raise RemoteDisconnected before the cache is
    consulted, which breaks SAM3D initialization. Rewriting a cached repo to
    "<repo>:<ref>" skips the probe and loads the local cache.
    """
    original_load = torch.hub.load
    if getattr(original_load, '_replicate_offline_hub', False):
        return
    def load_with_cached_ref(repo_or_dir, *args, **kwargs):
        if (
            isinstance(repo_or_dir, str)
            and ':' not in repo_or_dir
            and repo_or_dir.count('/') == 1
        ):
            owner, name = repo_or_dir.split('/')
            for ref in ('main', 'master'):
                cache_dir = os.path.join(torch.hub.get_dir(), f'{owner}_{name}_{ref}')
                if os.path.isdir(cache_dir):
                    repo_or_dir = f'{repo_or_dir}:{ref}'
                    break
        return original_load(repo_or_dir, *args, **kwargs)
    load_with_cached_ref._replicate_offline_hub = True
    torch.hub.load = load_with_cached_ref


def _generate_all_instances_worker(
    queue,
    deduplicated_all_masks,
    all_optimal_frame_ids,
    colors,
    world_points,
    extrinsics,
    config_file,
    compile_model,
    result_path,
):
    try:
        _install_offline_torch_hub()
        repo_root = Path(__file__).resolve().parents[1]
        import pickle
        import sys

        if str(repo_root) not in sys.path:
            sys.path.append(str(repo_root))

        inference_file = repo_root / "sam-3d-objects" / "notebook" / "inference.py"
        spec = importlib.util.spec_from_file_location("sam3d_notebook_inference", inference_file)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load inference module from {inference_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        Inference = module.Inference

        inference = Inference(config_file=config_file, compile=compile_model)
        all_instances = {}
        for category, category_masks in deduplicated_all_masks.items():
            all_instances[category] = []
            for instance_masks, optimal_frame_id in zip(category_masks, all_optimal_frame_ids[category]):
                image = colors[optimal_frame_id]
                mask = next(im["mask"] for im in instance_masks if im["frame_id"] == optimal_frame_id)
                pointmap = world_points[optimal_frame_id]
                extrinsic = extrinsics[optimal_frame_id]
                print(
                    f"[SAM3D subprocess] category={category}, frame={optimal_frame_id}, "
                    f"mask_sum={int(np.asarray(mask).sum())}"
                )
                instance_result = generate_3d_asset(image, mask, pointmap, extrinsic, inference)
                all_instances[category].append(instance_result)
        temporary_path = result_path + ".tmp"
        print(f"[SAM3D subprocess] writing all instances to {temporary_path}")
        with open(temporary_path, "wb") as file:
            pickle.dump(all_instances, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary_path, result_path)
        queue.put((True, result_path))
    except Exception:
        queue.put((False, traceback.format_exc()))
    finally:
        queue.close()
        queue.join_thread()


def generate_3d_asset_in_subprocess(
    deduplicated_all_masks,
    all_optimal_frame_ids,
    colors,
    world_points,
    extrinsics,
    config_file="./models/SAM3D/checkpoints/pipeline.yaml",
    compile_model=False,
    result_path="./outputs/sam3d_results.pkl",
):
    import pickle
    import time

    result_path = os.path.abspath(result_path)
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(
        target=_generate_all_instances_worker,
        args=(
            queue,
            deduplicated_all_masks,
            all_optimal_frame_ids,
            colors,
            world_points,
            extrinsics,
            config_file,
            compile_model,
            result_path,
        ),
    )
    process.start()
    try:
        deadline = time.monotonic() + 7200
        while True:
            try:
                ok, payload = queue.get(timeout=1)
                break
            except Empty:
                if not process.is_alive():
                    raise RuntimeError("SAM3D subprocess exited without returning a result")
                if time.monotonic() >= deadline:
                    process.terminate()
                    process.join(timeout=5)
                    raise RuntimeError("subprocess timed out waiting for result")

        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

        if not ok:
            raise RuntimeError(payload)
        with open(payload, "rb") as file:
            all_instances = pickle.load(file)
        # Keep the pickle: it documents the raw SAM3D output and lets the
        # replacement / refinement stages be re-run without the GPU models.
        return all_instances
    finally:
        queue.close()
        queue.cancel_join_thread()
