"""Build a side-by-side video: input footage (left) vs same-trajectory render (right)."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _ffmpeg():
    executable = shutil.which('ffmpeg')
    if executable:
        return executable
    fallback = Path(sys.executable).parent / 'ffmpeg'
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError('ffmpeg executable not found')


FFMPEG = _ffmpeg()


def _font(size):
    for path in (
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _fit_cover(image, width, height):
    """Resize preserving aspect ratio, then center-crop to (width, height)."""
    scale = max(width / image.width, height / image.height)
    resized = image.resize(
        (max(width, round(image.width * scale)), max(height, round(image.height * scale))),
        Image.LANCZOS,
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _extract_frames(video_path, directory, max_frames):
    subprocess.run([
        FFMPEG, '-y', '-loglevel', 'error', '-i', str(video_path),
        '-vsync', '0', str(Path(directory) / 'frame_%04d.png'),
    ], check=True)
    paths = sorted(Path(directory).glob('frame_*.png'), key=lambda path: int(path.stem.split('_')[-1]))
    if max_frames and len(paths) > max_frames:
        paths = paths[:max_frames]
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scene_dir')
    parser.add_argument('input_video')
    parser.add_argument('output_mp4')
    parser.add_argument('--fps', type=int, default=5)
    parser.add_argument('--width', type=int, default=888)
    parser.add_argument('--height', type=int, default=672)
    parser.add_argument('--max_frames', type=int, default=200)
    parser.add_argument('--header', type=int, default=32)
    parser.add_argument('--preview', default=None)
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    trajectory = scene_dir / 'videos' / 'capture_trajectory.mp4'
    if not trajectory.is_file():
        raise FileNotFoundError(trajectory)
    output_path = Path(args.output_mp4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path = Path(args.preview) if args.preview else output_path.with_suffix('.jpg')
    started = time.monotonic()

    with tempfile.TemporaryDirectory(prefix='.comparison_input_') as input_dir, \
         tempfile.TemporaryDirectory(prefix='.comparison_render_') as render_dir:
        source_frames = _extract_frames(args.input_video, input_dir, 0)
        rendered_frames = _extract_frames(trajectory, render_dir, args.max_frames)
        if len(rendered_frames) != args.max_frames:
            raise ValueError(f'Expected {args.max_frames} rendered frames, found {len(rendered_frames)}')
        if len(source_frames) < args.max_frames:
            raise ValueError(f'Input video has fewer than {args.max_frames} frames')
        # Same uniform sampling as src.utils.load_video_frames().
        indices = np.linspace(0, len(source_frames) - 1, args.max_frames).astype(int)
        print(f'Source frames: {len(source_frames)}; sampled: {indices[0]}..{indices[-1]}', flush=True)

        header = args.header
        canvas_size = (args.width * 2, args.height + header)
        command = [
            FFMPEG, '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{canvas_size[0]}x{canvas_size[1]}', '-r', str(args.fps),
            '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output_path),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        font = _font(18)
        try:
            for frame_index, (source_index, rendered_path) in enumerate(zip(indices, rendered_frames)):
                left = _fit_cover(Image.open(source_frames[source_index]).convert('RGB'), args.width, args.height)
                right = _fit_cover(Image.open(rendered_path).convert('RGB'), args.width, args.height)
                canvas = Image.new('RGB', canvas_size, 'white')
                canvas.paste(left, (0, header))
                canvas.paste(right, (args.width, header))
                draw = ImageDraw.Draw(canvas)
                draw.text((10, 7), 'Input video', fill='black', font=font)
                draw.text((args.width + 10, 7), 'Reconstructed scene (same trajectory)', fill='black', font=font)
                if frame_index == 0:
                    canvas.save(preview_path, quality=92)
                process.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())
                if frame_index % 20 == 0 or frame_index == args.max_frames - 1:
                    print(
                        f'[Comparison] frame={frame_index + 1}/{args.max_frames} '
                        f'source={source_index} elapsed={time.monotonic() - started:.1f}s',
                        flush=True,
                    )
        finally:
            process.stdin.close()
        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError(f'ffmpeg exited with {return_code}')
    duration = time.monotonic() - started
    timing = {
        'scene_dir': str(scene_dir.resolve()),
        'input_video': str(Path(args.input_video).resolve()),
        'output': str(output_path.resolve()),
        'seconds': round(duration, 1),
        'fps': args.fps,
        'frames': args.max_frames,
        'size': list(canvas_size),
    }
    output_path.with_name(output_path.stem + '_timing.json').write_text(json.dumps(timing, indent=2))
    print(f'Wrote {output_path}; elapsed={duration:.1f}s')


if __name__ == '__main__':
    main()
