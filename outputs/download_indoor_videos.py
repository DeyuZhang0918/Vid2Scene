"""Download public indoor videos from an explicit source manifest."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import requests


ID_PATTERN = re.compile(r'^[A-Za-z0-9_-]+$')


def probe_video(path):
    result = subprocess.run([
        'ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path),
    ], check=True, capture_output=True, text=True)
    metadata = json.loads(result.stdout)
    stream = next(stream for stream in metadata['streams'] if stream['codec_type'] == 'video')
    duration = float(stream.get('duration') or metadata['format']['duration'])
    if duration <= 0 or stream['width'] <= 0 or stream['height'] <= 0:
        raise ValueError(f'Invalid video dimensions or duration: {path}')
    frame_count = stream.get('nb_frames')
    if not frame_count:
        numerator, denominator = stream.get('avg_frame_rate', '0/1').split('/')
        frame_count = round(float(numerator) / float(denominator) * duration)
    return {
        'codec': stream['codec_name'],
        'width': stream['width'],
        'height': stream['height'],
        'duration_seconds': duration,
        'frame_count': int(frame_count),
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url, destination, max_bytes):
    part_path = destination.with_suffix(destination.suffix + '.part')
    headers = {'User-Agent': 'Vid2Scene/1.0 public-video-research'}
    with requests.get(url, headers=headers, stream=True, timeout=(20, 120), allow_redirects=True) as response:
        response.raise_for_status()
        content_type = response.headers.get('Content-Type', '')
        if 'text/html' in content_type.lower():
            raise ValueError(f'Download URL returned HTML instead of video: {url}')
        expected = int(response.headers.get('Content-Length', 0))
        if expected > max_bytes:
            raise ValueError(f'Video exceeds the {max_bytes}-byte limit: {expected}')
        received = 0
        next_report = 20 * 1024 * 1024
        with part_path.open('wb') as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                received += len(chunk)
                if received > max_bytes:
                    raise ValueError(f'Video exceeds the {max_bytes}-byte download limit')
                file.write(chunk)
                if received >= next_report:
                    print(f'[Download] {destination.name}: {received / 1024**2:.1f} MiB', flush=True)
                    next_report += 20 * 1024 * 1024
    if received == 0:
        raise ValueError(f'Empty response: {url}')
    part_path.replace(destination)


def write_preview(video_path, preview_path, duration):
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 6.0 / duration
    subprocess.run([
        'ffmpeg', '-y', '-loglevel', 'error', '-i', str(video_path),
        '-vf', f'fps={fps},scale=320:-2,tile=3x2', '-frames:v', '1', str(preview_path),
    ], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='inputs/indoor_videos/manifest.json')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--max_mb', type=int, default=1024)
    args = parser.parse_args()
    manifest_path = Path(args.manifest).resolve()
    entries = json.loads(manifest_path.read_text())
    if isinstance(entries, dict):
        entries = entries['videos']
    if args.ids:
        selected = set(args.ids)
        entries = [entry for entry in entries if entry['id'] in selected]
    if not entries:
        raise ValueError('No videos selected')
    ids = [entry['id'] for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError('Video IDs must be unique')
    for entry in entries:
        if not ID_PATTERN.fullmatch(entry['id']):
            raise ValueError(f'Unsafe video ID: {entry["id"]}')
        for field in ['source_url', 'license_url', 'download_url']:
            if not entry.get(field, '').startswith(('https://', 'http://')):
                raise ValueError(f'{entry["id"]}: {field} must be an HTTP(S) URL')

    report_path = manifest_path.with_name('downloaded_manifest.json')
    reports = []
    failures = []
    for entry in entries:
        video_path = manifest_path.parent / f'{entry["id"]}.mp4'
        print(f'[Download] {entry["id"]}: {entry["source_url"]}', flush=True)
        try:
            reused = False
            if video_path.is_file():
                try:
                    probe_video(video_path)
                    reused = True
                except Exception:
                    print(f'[Download] Replacing invalid existing file: {video_path}', flush=True)
            if not reused:
                download_file(entry['download_url'], video_path, args.max_mb * 1024 * 1024)
            report = dict(entry)
            report.update(probe_video(video_path))
            report['path'] = str(video_path)
            report['bytes'] = video_path.stat().st_size
            report['sha256'] = sha256_file(video_path)
            preview_path = manifest_path.parent / 'previews' / f'{entry["id"]}.jpg'
            write_preview(video_path, preview_path, report['duration_seconds'])
            report['preview'] = str(preview_path)
            reports.append(report)
            action = 'Reused' if reused else 'OK'
            print(f'[Download] {action}: {video_path}; {report["width"]}x{report["height"]}, {report["duration_seconds"]:.1f}s', flush=True)
        except Exception as error:
            failures.append({'id': entry['id'], 'error': str(error)})
            print(f'[Download] FAILED: {entry["id"]}: {error}', flush=True)
        report_path.write_text(json.dumps({'videos': reports, 'failures': failures}, indent=2))
    print(f'Wrote {report_path}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} downloads failed; inspect downloaded_manifest.json')


if __name__ == '__main__':
    main()
