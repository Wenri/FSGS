# Training logs — horns, LLFF, 3 views

Scalar curves extracted from tensorboard event files (images/histograms trimmed).
CSV columns: `step, tag, value, wall_time`.

| Run | CSV | Outcome |
|-----|-----|---------|
| 2024-02-28 16:13–16:33 | `run_2024-02-28_full10k.csv` | **Full 10k-iter run that produced the saved model** (`point_cloud/`, written 16:33:24). Test PSNR: 19.50 @1k → 20.26 @3k → 20.39 @10k. Final: 120,917 Gaussians, test L1 0.0572, train PSNR 35.27. |
| 2024-03-04 | `run_2024-03-04.csv` | Aborted at iter 2620 (test PSNR 18.31 @2k). Did not overwrite the saved model (saves occur at 5k/10k). |

Command (from `cfg_args`): `train.py --source_path .../nerf_llff_data/horns --model_path output/horns --eval --n_views 3` with `images_8`.

A dozen further event files (512 B–4.5 KB) were aborted launches from the same days with no meaningful data; they were dropped along with the raw event files after extraction.
