# League of Legends object detection

Local pipeline for detecting three object classes in League of Legends footage:

| ID | Class |
|---:|---|
| 0 | `minion_allied` |
| 1 | `minion_enemy` |
| 2 | `champion` |

The current training implementation uses Ultralytics YOLO. CVAT is used to review and correct annotations. Classification, jungle camp segmentation, RF-DETR and SegFormer are not implemented yet.

## Dataset layout

```text
lol/data/data.yaml
lol/data/data/
  train/images/  train/labels/
  val/images/    val/labels/
lol/data/data_practice/
  images/        labels/
```

Every image must have a YOLO `.txt` file with the same filename stem. An empty label file represents a reviewed image with no target objects. Dataset files, videos, model weights and training outputs are local and ignored by Git.

The dataset config has no machine-specific absolute path; Ultralytics resolves the split paths from the YAML location.

## Train

Run from the repository root with the project's Python environment:

```powershell
python src/main.py train
python src/main.py train --epochs 50 --name v3
python src/main.py train --weights runs/detect/TrainLoL/v2_3class-4/weights/best.pt --lr0 0.001
```

Before training, the command validates image/label pairs, class IDs, normalized coordinates and bounding-box sizes. The default initial weights are `yolo11s.pt` and the default run directory is `runs/detect/TrainLoL`.

You can validate a dataset folder directly:

```powershell
python src/validate_dataset.py lol/data/data/train/images lol/data/data/train/labels
```

## Model-assisted annotation loop

The model creates proposals in a separate directory. Import those proposals into CVAT, inspect and correct them, and only then import the reviewed export into `data_practice`. This keeps unreviewed predictions out of training data.

1. Put new gameplay frames in a folder, for example `incoming/images/`.
2. Generate proposals using the current model:

   ```powershell
   python src/autolabel.py --images incoming/images --labels incoming/proposals --model runs/detect/TrainLoL/v2_3class-4/weights/best.pt --conf 0.4
   ```

3. Package the proposals for CVAT:

   ```powershell
   python src/export_cvat_preannotations.py --images incoming/images --labels incoming/proposals --output incoming/cvat_proposals.zip
   ```

4. Create/open a CVAT task for the same images and import the ZIP as task annotations. Check the class mapping (`allied_minion`, `champion`, `small_raptor`, `raptor`, `enemy_minion`), then correct boxes, class IDs, missed objects and false detections. Delete any prediction you reject. Save/export the reviewed task annotations as YOLO 1.1.
5. Import the reviewed CVAT export. If the ZIP contains images:

   ```powershell
   python src/import_cvat_export.py path/to/reviewed.zip
   ```

   If images were extracted locally, extract the matching frames first and then use `--no-images`:

   ```powershell
   python src/extract_frames_from_cvat_zip.py path/to/reviewed.zip path/to/gameplay.mp4
   python src/import_cvat_export.py path/to/reviewed.zip --no-images
   ```

6. Preview the reviewed labels and validate them before merging:

   ```powershell
   python src/preview_labels.py
   python src/validate_dataset.py lol/data/data_practice/images lol/data/data_practice/labels
   python src/main.py merge --prefix _p2
   ```

7. Train a new run and use it to create the next set of proposals. Keep the validation split grouped by match or source video where possible, so neighboring frames do not make evaluation look better than real-world performance.

The CVAT importer rejects unknown class order and malformed boxes. It maps CVAT classes `0 -> 0`, `1 -> 2`, `4 -> 1`; the two jungle classes are dropped. Empty annotations are retained as empty label files.

## Other utilities

- `src/videos_pipeline.py` extracts sampled frames from videos.
- `src/live_screen_capture.py` runs the detector over the primary screen.
- `src/preview_labels.py` previews boxes in a dataset folder.

Training data and recordings are not part of this repository. Do not treat validation metrics from adjacent frames of the same match as an independent estimate of generalization.
