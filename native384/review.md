# Reviewing camera frames

The collector sends a frame to `Pending` when the highest native probability is strictly below 90%. Each PNG contains the 384 × 384 RGB crop the model saw. Its filename gives the top class and confidence truncated to two decimal places. The matching JSON in `Details` records the original JPEG path, SHA-256, full probability vector, threshold, model hash and container image ID.

Move each PNG into the folder for the class you see. Keep its filename. Set aside ambiguous frames or genuine Snow outside the five training folders. Removing a PNG from Pending dismisses it. The collector remembers completed frames even after you move or delete a PNG.

The trainer reads Clear, Wisps, Mostly Cloudy, Overcast and Rain. You can also move existing examples between folders, remove examples, or add a camera JPEG directly to a class. New and moved files use the folder's label at the next training run. Each receives five times the training weight of an untouched original PNG. Only original PNGs with a raw Chromium probability of at least 0.9999999403953552 enter training and validation. This is the highest score in the December export, one float32 step below 100%. The filter runs before probability normalization and preserves all original files. Human labels bypass this cutoff. The trainer selects epochs using unweighted validation loss on held-out dates.

If both a camera JPEG and its reviewed PNG are in the same class, the trainer counts them once when the preprocessed pixels match. It keeps both files on disk. Different classes or different pixels for the same frame stop training so you can resolve the conflict.

## Collecting new frames

Run `review_archive.py` periodically on a Unix host with Python 3 and Docker. It scans the archive beginning at the local capture time supplied by `--since` and catches up after downtime. Only the native image runs. The host accesses the archive and review folder. Docker needs access to the worker script and scratch directory.

```sh
python3 native384/review_archive.py \
  --archive /path/to/allsky/images --since 20261211_140000 \
  --scratch /path/to/docker-shared-scratch --review /path/to/review \
  --native simpleclouddetect:plus-20261213-amd64 \
  --model /path/to/review/model/sky.onnx
```

After retraining, copy the validated ONNX file to `model/sky.onnx.new` in the review folder, then rename it to `model/sky.onnx`. The next run picks it up without a container rebuild. Keep the same input format and class order as the image.

Each run snapshots the external model in the scratch directory, mounts it read-only in every batch and checks the worker's SHA-256 before saving scores. A missing file or mismatched hash stops the run. Omitting `--model` selects the bundled model.

Keep `scores.sqlite3` with the review folder. It records every successful score, including historical comparisons. A model change applies only to unprocessed frames. Failed frames remain eligible for retry.
