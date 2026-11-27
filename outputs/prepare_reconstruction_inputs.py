"""Prepare official RGB-D research sequences as high-quality MP4 inputs."""

import argparse
import json
import os
import subprocess
import tarfile
from pathlib import Path

from download_indoor_videos import download_file, probe_video, sha256_file, write_preview


def convert_video(source, destination, frame_directory=None, fps=30):
    command = ['ffmpeg', '-y', '-loglevel', 'error']
    if frame_directory is not None:
        command += ['-framerate', str(fps), '-i', str(frame_directory / 'frame_%06d.png')]
    else:
        command += ['-i', str(source)]
    command += [
        '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination),
    ]
    subprocess.run(command, check=True)


def extract_icl_rgb_frames(archive_path, destination):
    destination.mkdir(parents=True, exist_ok=True)
    extracted = []
    with tarfile.open(archive_path, mode='r:*') as archive:
        for member in archive:
            if not member.isfile():
                continue
            member_path = Path(member.name)
            if member_path.suffix.lower() != '.png' or 'rgb' not in member_path.parts:
                continue
            target = (destination / member_path).resolve()
            try:
                target.relative_to(destination.resolve())
            except ValueError as error:
                raise ValueError(f'Unsafe archive member: {member.name}') from error
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open('wb') as output:
                output.write(source.read())
            extracted.append(target)
    if not extracted:
        raise ValueError(f'No RGB PNG frames found in {archive_path}')
    extracted.sort(key=lambda path: float(path.stem) if path.stem.replace('.', '', 1).isdigit() else path.name)
    frame_directory = destination / 'ordered_frames'
    frame_directory.mkdir(exist_ok=True)
    for frame_id, source in enumerate(extracted):
        target = frame_directory / f'frame_{frame_id:06d}.png'
        if target.exists():
            if os.path.samefile(source, target):
                continue
            target.unlink()
        os.link(source, target)
    return frame_directory, len(extracted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='inputs/reconstruction_videos/manifest.json')
    parser.add_argument('--max_mb', type=int, default=4096)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    entries = json.loads(manifest_path.read_text())
    if isinstance(entries, dict):
        entries = entries['videos']
    if not entries:
        raise ValueError('No reconstruction inputs selected')
    reports = []
    failures = []
    report_path = manifest_path.with_name('prepared_manifest.json')
    for entry in entries:
        video_id = entry['id']
        video_path = manifest_path.parent / f'{video_id}.mp4'
        preview_path = manifest_path.parent / 'previews' / f'{video_id}.jpg'
        source_path = manifest_path.parent / 'downloads' / Path(entry['download_url']).name
        source_path.parent.mkdir(parents=True, exist_ok=True)
        print(f'[Prepare] {video_id}: {entry["source_url"]}', flush=True)
        try:
            source_frame_count = None
            if not video_path.is_file():
                if not source_path.is_file():
                    download_file(entry['download_url'], source_path, args.max_mb * 1024 * 1024)
                else:
                    print(f'[Prepare] Reusing downloaded source: {source_path}', flush=True)
                if entry['format'] == 'avi':
                    convert_video(source_path, video_path)
                    source_frame_count = None
                elif entry['format'] == 'icl_tum_tar':
                    frames, source_frame_count = extract_icl_rgb_frames(
                        source_path, manifest_path.parent / 'extracted' / video_id
                    )
                    convert_video(source_path, video_path, frame_directory=frames)
                else:
                    raise ValueError(f'Unsupported input format: {entry["format"]}')
            metadata = probe_video(video_path)
            write_preview(video_path, preview_path, metadata['duration_seconds'])
            report = dict(entry)
            report.update({
                'path': str(video_path.relative_to(Path.cwd())),
                'preview': str(preview_path.relative_to(Path.cwd())),
                'source_archive': str(source_path.relative_to(Path.cwd())),
                'source_sha256': sha256_file(source_path),
                'sha256': sha256_file(video_path),
                'source_frame_count': source_frame_count,
                **metadata,
            })
            reports.append(report)
            print(
                f'[Prepare] OK: {video_id}: {metadata["width"]}x{metadata["height"]}, '
                f'{metadata["duration_seconds"]:.1f}s, {metadata["frame_count"]} frames',
                flush=True,
            )
        except Exception as error:
            failures.append({'id': video_id, 'error': str(error)})
            print(f'[Prepare] FAILED {video_id}: {error}', flush=True)
        report_path.write_text(json.dumps({'videos': reports, 'failures': failures}, indent=2))
    print(f'Wrote {report_path}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} reconstruction inputs failed')


if __name__ == '__main__':
    main()
