"""Queue new camera frames when native confidence is below 90%. Safe to rerun."""
import argparse
import fcntl
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import ExitStack, closing
from datetime import datetime, timedelta
from pathlib import Path

CAMERA = re.compile(r"image_ccd\d+_(\d{8}_\d{6})\.jpg$", re.I)
BATCH = 32
REVIEW_THRESHOLD = 0.90


def scan_hours(root, since):
    earliest = (datetime.strptime(since, "%Y%m%d_%H%M%S") - timedelta(days=1)).strftime("%Y%m%d")
    for day in sorted(root.iterdir()):
        if len(day.name) == 8 and day.name.isdigit() and day.name >= earliest:
            for period in ("day", "night"):
                yield from sorted((day / period).glob("[0-9][0-9]"))


def run_model(image, batch, model):
    worker = Path(__file__).with_name("review_score.py").resolve()
    cmd = ["docker", "run", "--rm", "--init", "--network", "none", "--platform", "linux/amd64",
           "-e", "IMAGE_URL=unused", "-e", "DETECT_INTERVAL=60", "-e", "PYTHONPATH=/app",
           "-v", f"{worker}:/review_score.py:ro", "-v", f"{batch}:/batch"]
    if model is not None:
        cmd.extend(["-e", "MODEL_PATH=/models/sky.onnx",
                    "--mount", f"type=bind,src={model},dst=/models/sky.onnx,readonly"])
    subprocess.run(cmd + [image, "python", "/review_score.py"], check=True, timeout=600)
    return json.loads((batch / "native.json").read_text())


def publish(db, review):
    for path, name in db.execute("SELECT path,png FROM frames WHERE published=0").fetchall():
        stage = review / ".outbox" / name
        if stage.exists():
            stage.replace(review / "Pending" / name)
        # A crash after rename and a subsequent user move must not recreate the PNG.
        with db:
            db.execute("UPDATE frames SET published=1 WHERE path=?", (path,))


def score(paths, args, image, db, model, expected_sha):
    with tempfile.TemporaryDirectory(prefix=".batch-", dir=args.scratch) as tmp:
        batch = Path(tmp)
        batch.chmod(0o777)  # writable by the unprivileged container user
        frames = {}
        for index, path in enumerate(paths):
            local = batch / f"{index:04d}.jpg"
            try:
                stat = path.stat()
                data = path.read_bytes()
                if len(data) != stat.st_size or path.stat().st_mtime_ns != stat.st_mtime_ns:
                    continue
                local.write_bytes(data)
                frames[local.name] = (path, hashlib.sha256(data).hexdigest())
            except OSError as exc:
                print(f"Retrying {path} next scan: {exc}", flush=True)
        if not frames:
            return
        run = run_model(image, batch, model)
        if expected_sha is not None and run["model_sha256"] != expected_sha:
            raise RuntimeError(f"Expected model {expected_sha}, worker used {run['model_sha256']}")
        for key, (path, digest) in frames.items():
            if key not in run["results"]:
                print(f"Retrying unscored frame {path}", flush=True)
                continue
            relative = str(path.relative_to(args.archive))
            scores = run["results"][key]
            label = max(scores, key=scores.get)
            confidence = scores[label]
            info = {
                "source": relative,
                "source_jpeg_sha256": digest,
                "review_threshold": REVIEW_THRESHOLD,
                "native": {"class": label, "scores": scores,
                           "model_sha256": run["model_sha256"], "image_id": image},
            }
            name = None
            if confidence < REVIEW_THRESHOLD:
                # Truncate the display so borderline frames never show 90.00%.
                percent = int(confidence * 10000) / 100
                name = f"{path.stem}__native-{label}-{percent:.2f}%.png"
                shutil.copyfile((batch / key).with_suffix(".png"), args.review / ".outbox" / name)
                details = args.review / "Details" / (path.stem + ".json")
                tmp_details = details.with_suffix(".tmp")
                tmp_details.write_text(json.dumps(info, indent=2) + "\n")
                tmp_details.replace(details)
            with db:
                db.execute("INSERT INTO frames VALUES (?,?,?,?)",
                           (relative, json.dumps(info), name, int(name is None)))
        publish(db, args.review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "scratch", "review"):
        parser.add_argument("--" + key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--since", required=True, help="First local capture timestamp, YYYYMMDD_HHMMSS")
    parser.add_argument("--native", default="simpleclouddetect:native384-amd64")
    parser.add_argument("--model", type=Path, help="External ONNX file (default: model bundled in the image)")
    args = parser.parse_args()
    for name in (".outbox", "Pending", "Details"):
        (args.review / name).mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        lock = stack.enter_context((args.review / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        db = stack.enter_context(closing(sqlite3.connect(args.review / "scores.sqlite3")))
        model = expected_sha = None
        if args.model is not None:
            # Keep all batches on one version even if a new model is published mid-run.
            tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix=".model-", dir=args.scratch))
            model = Path(tmp) / "sky.onnx"
            shutil.copyfile(args.model, model)
            model.chmod(0o444)
            expected_sha = hashlib.sha256(model.read_bytes()).hexdigest()
            print(f"Review model: {args.model} sha256={expected_sha}", flush=True)
        db.execute("CREATE TABLE IF NOT EXISTS frames(path TEXT PRIMARY KEY, predictions TEXT, png TEXT, published INTEGER)")
        db.execute("CREATE INDEX IF NOT EXISTS unpublished ON frames(published) WHERE published=0")
        db.execute("CREATE TABLE IF NOT EXISTS scanned(hour TEXT PRIMARY KEY, mtime INTEGER)")
        publish(db, args.review)
        image = None
        incomplete = []
        before = db.execute("SELECT COUNT(*),COUNT(png) FROM frames").fetchone()
        for hour in scan_hours(args.archive, args.since):
            stamp = hour.stat().st_mtime_ns
            rel = str(hour.relative_to(args.archive))
            if db.execute("SELECT 1 FROM scanned WHERE hour=? AND mtime=?", (rel, stamp)).fetchone():
                continue
            pending = []
            settled = True
            for path in sorted(hour.iterdir()):
                match = CAMERA.fullmatch(path.name)
                if not match or match[1] < args.since:
                    continue
                if db.execute("SELECT 1 FROM frames WHERE path=?", (str(path.relative_to(args.archive)),)).fetchone():
                    continue
                if time.time() - path.stat().st_mtime < 20:
                    settled = False
                else:
                    pending.append(path)
            if pending and image is None:
                image = subprocess.check_output(
                    ["docker", "image", "inspect", "--format", "{{.Id}}", args.native], text=True
                ).strip()
            for start in range(0, len(pending), BATCH):
                score(pending[start:start+BATCH], args, image, db, model, expected_sha)
            missing = [p for p in pending if not db.execute(
                "SELECT 1 FROM frames WHERE path=?", (str(p.relative_to(args.archive)),)
            ).fetchone()]
            incomplete.extend(missing)
            if settled and not missing:
                with db:
                    db.execute("INSERT OR REPLACE INTO scanned VALUES (?,?)", (rel, stamp))
        total, queued = db.execute("SELECT COUNT(*),COUNT(png) FROM frames").fetchone()
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {total - before[0]} new frames scored, {queued - before[1]} queued below {REVIEW_THRESHOLD:.0%}", flush=True)
        if incomplete:
            raise SystemExit(f"{len(incomplete)} frame(s) pending retry, first: {incomplete[0]}")


if __name__ == "__main__":
    main()
