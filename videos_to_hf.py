#!/usr/bin/env python3
"""Download the videos in a list, pack them into password-protected ~10 GB RAR
archives (DATA1.rar, DATA2.rar, ...) and upload each one to a PRIVATE Hugging Face
repo. Videos and archives are deleted locally after each successful upload.

Meant for a rented Linux server (run setup_server.sh there first), not your PC.

    export HF_TOKEN=hf_xxx
    python3 videos_to_hf.py skin_videos.txt              # asks for the archive password
    python3 videos_to_hf.py skin_videos.txt --dry-run    # check everything, download nothing

Safe to stop (Ctrl+C) and run again: uploaded archives are remembered in
<work>/state.json and videos already downloaded are reused.
To see what is inside an archive:  rar l -hp<password> DATA1.rar
"""

import argparse
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

from huggingface_hub import HfApi

GB = 1000 ** 3
VIDEO_FILE = re.compile(r"\[([\w-]{11})\]\.(mp4|mkv|webm)$")
ARCHIVE_NAME = re.compile(r"^DATA(\d+)\.rar$")


def log(msg, color=""):
    colors = {"red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m", "cyan": "\033[36m"}
    start, end = (colors[color], "\033[0m") if color and sys.stdout.isatty() else ("", "")
    print(f"{start}[{datetime.now():%H:%M:%S}] {msg}{end}", flush=True)


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1000


def human_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


# --- list and state -----------------------------------------------------------

def parse_list(path):
    videos, seen = [], set()
    with open(path, encoding="utf-8-sig") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            url, _, comment = line.partition("#")
            m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
            if not m:
                log(f"Line {n}: no video id found, skipped: {line}", "yellow")
                continue
            vid = m.group(1)
            if vid in seen:
                continue
            seen.add(vid)
            name = re.sub(r'[\\/:*?"<>|%]+', "", comment).strip() or vid
            videos.append({"id": vid, "url": url.strip(), "name": name})
    return videos


def load_state(path):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {"next_index": 1, "archives": {}, "failed": {}}


def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def downloaded_files(dl_dir):
    """Finished downloads in dl_dir, as {video_id: path}."""
    found = {}
    for name in sorted(os.listdir(dl_dir)):
        m = VIDEO_FILE.search(name)
        if m and not re.search(r"\.f\d+\.\w+$", name):
            found[m.group(1)] = os.path.join(dl_dir, name)
    return found


# --- steps ----------------------------------------------------------------------

def download(video, dl_dir, args):
    out = os.path.join(dl_dir, f"{video['name']} [{video['id']}].%(ext)s")
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist",
           "-f", "bv*+ba/b", "-S", args.format_sort, "--merge-output-format", "mp4",
           "--retries", "10", "--fragment-retries", "10", "-o", out]
    if args.cookies:
        cmd += ["--cookies", args.cookies]
    cmd.append(video["url"])

    for attempt in range(1, args.retries + 1):
        log(f"DOWNLOAD {video['name']} ({video['id']}) - attempt {attempt}/{args.retries}", "cyan")
        if subprocess.run(cmd).returncode == 0:
            path = downloaded_files(dl_dir).get(video["id"])
            if path:
                log(f"OK {os.path.basename(path)} ({human(os.path.getsize(path))})", "green")
                return path
        if attempt < args.retries:
            wait = min(30 * 2 ** (attempt - 1), 300)
            log(f"Download failed, retrying in {wait}s", "yellow")
            time.sleep(wait)
    log(f"GIVING UP on {video['name']} ({video['url']})", "red")
    return None


def pack(files, archive, password, rar_bin, contents_file):
    if os.path.exists(archive):
        os.remove(archive)
    cmd = [rar_bin, "a", "-m0", "-ep1", "-y", "-idq", "-hp" + password, archive, contents_file] + files
    log(f"PACK {os.path.basename(archive)}: {len(files)} videos", "cyan")
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError("rar failed while packing")
    log(f"TEST {os.path.basename(archive)} ({human(os.path.getsize(archive))})", "cyan")
    if subprocess.run([rar_bin, "t", "-idq", "-hp" + password, archive]).returncode != 0:
        raise RuntimeError("rar test of the new archive failed")


def ensure_private(api, repo):
    if not api.repo_info(repo, repo_type="model").private:
        log(f"STOP: {repo} is not private. Nothing will be uploaded to a public repo.", "red")
        sys.exit(2)


def upload(api, repo, path, retries):
    name = os.path.basename(path)
    size = os.path.getsize(path)
    for attempt in range(1, retries + 1):
        ensure_private(api, repo)
        log(f"UPLOAD {name} ({human(size)}) - attempt {attempt}/{retries}", "cyan")
        start = time.time()
        try:
            api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo,
                            repo_type="model", commit_message=f"Upload {name}")
            elapsed = time.time() - start
            log(f"UPLOADED {name} in {human_time(elapsed)} (avg {human(size / max(elapsed, 1))}/s)", "green")
            return True
        except KeyboardInterrupt:
            raise
        except Exception as e:
            log(f"Upload failed: {type(e).__name__}: {e}", "red")
            if attempt < retries:
                wait = min(30 * 2 ** (attempt - 1), 600)
                log(f"Retrying in {wait}s", "yellow")
                time.sleep(wait)
    return False


# --- main -----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Download videos, pack into password RARs, upload to a private HF repo")
    p.add_argument("list", help="text file with one video URL per line (# comment = name)")
    p.add_argument("--repo", default="aiguard/dragon", help="private HF model repo (default aiguard/dragon)")
    p.add_argument("--work", default="work", help="working folder (default ./work)")
    p.add_argument("--size-gb", type=float, default=10, help="pack when downloads reach this size (default 10)")
    p.add_argument("--password-file", help="file holding the archive password (default: $ARCHIVE_PASSWORD or ask)")
    p.add_argument("--cookies", help="cookies.txt for YouTube, if it asks to sign in")
    p.add_argument("--format-sort", default="res:480,ext", help="yt-dlp -S value (default res:480,ext = 480p)")
    p.add_argument("--retries", type=int, default=5, help="attempts per download and per upload (default 5)")
    p.add_argument("--rar", default="rar", help="rar program (default: rar on PATH)")
    p.add_argument("--remote-state", action="store_true",
                   help="keep state.json in the HF repo (needed on GitHub Actions, where the disk starts empty)")
    p.add_argument("--time-limit-min", type=float, default=0,
                   help="stop downloading after this many minutes, pack and upload what is ready (0 = no limit)")
    p.add_argument("--dry-run", action="store_true", help="check list, token, repo and tools; download nothing")
    args = p.parse_args()

    deno_bin = os.path.expanduser("~/.deno/bin")
    if os.path.isdir(deno_bin):
        os.environ["PATH"] = deno_bin + os.pathsep + os.environ.get("PATH", "")

    videos = parse_list(args.list)
    work = os.path.abspath(args.work)
    dl_dir = os.path.join(work, "downloads")
    out_dir = os.path.join(work, "archives")
    for d in (dl_dir, out_dir):
        os.makedirs(d, exist_ok=True)
    state_path = os.path.join(work, "state.json")

    token = os.environ.get("HF_TOKEN")
    if not token:
        token = getpass.getpass("Hugging Face token (hidden): ").strip()
    api = HfApi(token=token)
    log(f"Logged in as {api.whoami()['name']}", "cyan")
    if not api.repo_exists(args.repo, repo_type="model"):
        api.create_repo(args.repo, repo_type="model", private=True)
        log(f"Created private repo {args.repo}", "green")
    ensure_private(api, args.repo)

    remote = api.list_repo_files(args.repo, repo_type="model")
    if args.remote_state and "state.json" in remote:
        api.hf_hub_download(args.repo, "state.json", repo_type="model", local_dir=work)
        log("Loaded state.json from the repo", "cyan")
    state = load_state(state_path)

    def persist():
        save_state(state_path, state)
        if args.remote_state:
            try:
                api.upload_file(path_or_fileobj=state_path, path_in_repo="state.json", repo_id=args.repo,
                                repo_type="model", commit_message="Update state.json")
            except Exception as e:
                log(f"Could not upload state.json: {type(e).__name__}: {e}", "yellow")

    taken = [int(m.group(1)) for m in (ARCHIVE_NAME.match(f) for f in remote) if m]
    state["next_index"] = max([state["next_index"]] + [i + 1 for i in taken])

    done = {vid for ids in state["archives"].values() for vid in ids}
    pending = downloaded_files(dl_dir)
    todo = [v for v in videos if v["id"] not in done]
    limit = args.size_gb * GB

    log(f"Repo {args.repo} (private). Archives already uploaded: {len(state['archives'])}; "
        f"next is DATA{state['next_index']}.rar")
    log(f"{len(videos)} videos in list, {len(done)} already uploaded, {len(pending)} downloaded and waiting, "
        f"{len(todo) - len([v for v in todo if v['id'] in pending])} to download")
    free = shutil.disk_usage(work).free
    log(f"Free disk space in {work}: {human(free)} (need about {human(2.2 * limit)})",
        "yellow" if free < 2.2 * limit else "")

    if args.dry_run:
        missing = [t for t in (args.rar, "ffmpeg", "deno") if not shutil.which(t)]
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            missing.append("yt-dlp (python module)")
        log("Missing tools: " + ", ".join(missing) if missing else "All tools found",
            "yellow" if missing else "green")
        log("Dry run: nothing downloaded or uploaded.", "cyan")
        return

    if args.password_file:
        with open(args.password_file, encoding="utf-8-sig") as fh:
            password = fh.read().strip()
    else:
        password = os.environ.get("ARCHIVE_PASSWORD", "")
    while not password:
        first = getpass.getpass("Archive password (hidden): ")
        if first and first == getpass.getpass("Repeat password: "):
            password = first
        else:
            log("Passwords empty or different, try again", "yellow")

    names = {v["id"]: v["name"] for v in videos}

    def flush():
        files = downloaded_files(dl_dir)
        if not files:
            return
        index = state["next_index"]
        archive = os.path.join(out_dir, f"DATA{index}.rar")
        contents = os.path.join(out_dir, f"DATA{index}_contents.txt")
        with open(contents, "w", encoding="utf-8") as fh:
            for vid, path in files.items():
                fh.write(f"{os.path.basename(path)}\t{os.path.getsize(path)}\thttps://www.youtube.com/watch?v={vid}\n")
        pack(list(files.values()), archive, password, args.rar, contents)
        if not upload(api, args.repo, archive, args.retries):
            log("Upload kept failing. Stopping; run the script again to retry this archive.", "red")
            sys.exit(1)
        state["archives"][f"DATA{index}.rar"] = list(files.keys())
        state["next_index"] = index + 1
        persist()
        for path in list(files.values()) + [archive, contents]:
            os.remove(path)
        log(f"DATA{index}.rar done: {', '.join(names.get(v, v) for v in files)}", "green")

    run_start = time.time()
    time_up = False
    batch = sum(os.path.getsize(f) for f in pending.values())
    for i, video in enumerate(todo, 1):
        if video["id"] in pending:
            continue
        if args.time_limit_min and time.time() - run_start > args.time_limit_min * 60:
            log(f"Time limit of {args.time_limit_min:.0f} min reached: packing what is ready, then stopping.", "yellow")
            time_up = True
            break
        log(f"===== Video {i}/{len(todo)} | batch {human(batch)} / {human(limit)} =====")
        path = download(video, dl_dir, args)
        if not path:
            state["failed"][video["id"]] = video["name"]
            save_state(state_path, state)
            continue
        state["failed"].pop(video["id"], None)
        batch += os.path.getsize(path)
        if batch >= limit:
            flush()
            batch = 0
    flush()
    persist()

    if time_up:
        log("Not finished yet. Run it again (re-run the workflow) to continue.", "yellow")
        sys.exit(3)
    log(f"===== Finished in {human_time(time.time() - run_start)} =====", "cyan")
    for name, ids in state["archives"].items():
        log(f"  {name}: {len(ids)} videos")
    if state["failed"]:
        log(f"{len(state['failed'])} videos failed (run again to retry them):", "yellow")
        for vid, name in state["failed"].items():
            log(f"  {name}  https://www.youtube.com/watch?v={vid}", "yellow")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Stopped (Ctrl+C). Run again to continue where it left off.", "yellow")
        sys.exit(130)
