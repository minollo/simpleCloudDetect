# Reviewing camera frames

Open the review directory's `Pending` folder. Each PNG shows the 384 × 384 RGB crop the native model saw. The filename gives each model's top class and confidence. The matching JSON under `Details` records the path to the full camera JPEG, its SHA-256, both probability vectors, model hashes and container image IDs.

Move a reviewed PNG into the training dataset folder with the class **you** see. Either model can be right, or the correct class can be a third one. Keep the filename so the image can be linked to its predictions. Move ambiguous frames or genuine Snow frames outside the five training folders. Removing a PNG from Pending dismisses it. The collector remembers completed frames even after you move or delete a PNG.

The trainer reads Clear, Wisps, Mostly Cloudy, Overcast and Rain. You can also move existing examples between folders, remove examples, or add a camera JPEG directly to a class. At the next training run, new and moved files use the folder's human label. Untouched December PNGs retain the original Chromium probability targets and date split. A folder edit takes effect when a new model is trained and deployed.

## Collecting new comparisons

Run `review_archive.py` periodically on a Unix host with Python 3 and Docker. It scans the timestamped all-sky archive, beginning at the local capture timestamp supplied by `--since`, and catches up after downtime. Each worker runs in its deployment image and scores the same staged JPEG. Both workers exit after a batch. SQLite in the review directory records every successful comparison. Frame failures remain eligible for retry. Keep the database when moving the queue. Start a separate review directory to rescore with a different model pair.

```sh
python3 native384/review_archive.py \
  --archive /path/to/allsky/images --since 20261211_140000 \
  --teacher /path/to/keras-model-and-labels \
  --scratch /path/to/docker-shared-scratch --review /path/to/review \
  --native simpleclouddetect:native384-amd64 \
  --chromium simpleclouddetect:headless-shell-bench
```

The teacher directory contains the inference-ready `keras_model.h5` and `labels.txt`. The Docker daemon must be able to bind-mount that directory, the worker script and the scratch directory. The review folder and archive are accessed by the host. The archive is read-only to the collector.
