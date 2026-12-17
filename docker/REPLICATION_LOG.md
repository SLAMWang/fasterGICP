---
venue: RAL
year: 2022
repo: SLAMWang__fasterGICP
url: https://github.com/SLAMWang/fasterGICP
commit: 756ec24
paper: "FasterGICP: Acceptance-Rejection Sampling Based 3D Lidar Odometry"
languages: C++ (CUDA optional, unused)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/fetch_kitti.py, docker/eval_kitti.py
base_image: ubuntu:18.04
gpu_required: "no"
data: downloaded KITTI raw 2011_09_30_drive_0016 Velodyne scans only (= odometry seq 04, 271 scans, 0.52 GB) + data_odometry_poses.zip (1.3 MB) from the public KITTI S3 mirror by HTTP range requests; seq 05 first 600 scans (1.2 GB) as extra run
demo: upstream gicp_kitti run on KITTI seq 04 with FasterGICP (both acceptance-rejection filters on) and the fast_gicp baseline (filters off), KITTI odometry metric and registration time for each
run_command: docker build -t osrr/slamwang__fastergicp:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/kitti:/data osrr/slamwang__fastergicp:demo
result: partial
result_detail: "KITTI seq 04 scan-to-scan: FasterGICP t_err 1.09 % / 0.66 deg/100m, gicp.align 135 ms/scan vs baseline 1.15 % / 0.61 deg/100m, 177 ms/scan (1.31x faster, 3 threads); scan-to-model: 1.26 % vs 1.31 %, 431 vs 488 ms/scan; seq 05 (600 scans): 1.30 % vs 1.34 %; [demo] RESULT: PASS; paper numbers not checked (paper PDF not available)"
fixes: kitti.cpp never assigns gt_pose_path (std::out_of_range on first scan), image's copy patched to read it from settings.txt; align() time printed (measured but never printed upstream); PCLVisualizer run under Xvfb; settings.txt generated at run time (upstream has a placeholder path); OMP_NUM_THREADS=3; Ubuntu 18.04 for OpenCV 3 (<opencv/cv.h>)
image_size: 1.96 GB
build_minutes: 5
work_minutes: 60
date: "2026-12-17"
---

## Summary

FasterGICP adds a two-step acceptance-rejection point filter to fast_gicp's GICP lidar odometry. The
upstream KITTI program builds as is on Ubuntu 18.04 (PCL 1.8, OpenCV 3.2) but crashes on the first scan
because the ground-truth path is never assigned; with a one-line build-time patch of the image's copy it
runs headless (Xvfb for its trajectory viewer). On KITTI seq 04 the FasterGICP setting is about 1.3x faster
per registration than the same code with the filters off (fast_gicp baseline), with similar accuracy
(1.09 % vs 1.15 % translational error). Logged as partial: the paper PDF was not available, so the
numbers could not be compared with the paper's table, only 04 and part of 05 were run (not the full
00-10 benchmark), and timing was on 3 CPU threads.

## Repository

- fast_gicp fork (CMake, no ROS). Builds `libfast_gicp.so` and `gicp_kitti` (`src/kitti.cpp`).
  `src/imageProjection.cpp` (LeGO-LOAM range image) is linked but unused; `campus.cpp`, `align.cpp`,
  `featureAssociation.cpp` are not built. CUDA VGICP/NDT is optional (needs thirdparty/nvbio, not in the
  repo) and not used by the KITTI program.
- `gicp_kitti` reads `../include/settings.txt` (resolution, `use_sampling` = first filter,
  `use_prob_kernal` = second filter, `use_scan2model` s/m, `kitti_path`, `kitti_sequence`, `save_path`),
  writes the trajectory (KITTI format, cam0 frame through a hard-coded velo->cam matrix, that of the
  2011_10_03 drives), per-frame relative errors vs ground truth and matching errors.
- The filters (`include/fast_gicp/gicp/impl/fast_gicp_impl.hpp`): first step rejects a source point with
  probability 1 - exp(-s3^2/0.25) (s3 = smallest normalized singular value of its covariance); second step
  skips a correspondence with probability exp(-e^2/0.01) (e = Mahalanobis error). Both act only after scan
  50 and use `rand()` inside OpenMP loops.
- `run.sh` passes command-line arguments that the program ignores. No tests, no Docker files, no data.

## Steps

1. Read README, CMakeLists, kitti.cpp, settings.txt. `include/utility.h` includes `<opencv/cv.h>`
   (OpenCV 3 only), so the image is `ubuntu:18.04` with distro `libpcl-dev` 1.8, `libopencv-dev` 3.2,
   Eigen, Boost, plus `xvfb`, `python3-numpy`.
2. `kitti.cpp` declares `gt_pose_path` but never assigns it: `load_pose_kitti("")` reads nothing and
   `transpose.at(i)` would throw `std::out_of_range` on the first scan. The Dockerfile seds the image's
   copy of `src/kitti.cpp` to add `fs["gt_pose_path"]>>gt_pose_path;` (upstream file untouched). Later a
   second sed prints the `gicp.align()` time that kitti.cpp measures (`start`/`end`) but never prints, as
   `[align_ms] <scan> <ms>`, to compare registration time without I/O and the viewer.
3. First build succeeded (apt 276 s, `make -j3` 26 s, no errors). All builds `make -j3`, all runs
   `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`, `OMP_NUM_THREADS=3` (the container otherwise sees 16 cores).
4. `docker/run_demo.sh` generates `settings.txt` in a temp work dir (the program needs
   `../include/settings.txt` relative to its cwd and `<kitti_path>sequences/<seq>/velodyne`), runs
   `gicp_kitti` under `xvfb-run` twice (FasterGICP 1/1, baseline 0/0), and evaluates each trajectory with
   `docker/eval_kitti.py` (Python port of the KITTI devkit metric, reused from the F-LOAM replication, with a
   default cam-frame mode since gicp_kitti already writes cam0 poses). `docker/fetch_kitti.py` (also reused)
   extracts only the Velodyne scans from the public KITTI raw mirror; here the seq 04/05 scans already
   fetched for F-LOAM were mounted read-only, and a 3-scan fetch in this image (Python 3.6) gave
   byte-identical files.
5. Calibration check: re-expressing the trajectories with the seq 04 (2011_09_30) calibration instead of the
   hard-coded 2011_10_03 matrix gives 1.29 % / 1.27 % instead of 1.15 % / 1.15 %; the demo keeps the
   upstream behaviour.
6. Runs: seq 04 scan-to-scan (default), seq 04 scan-to-model (`MATCHING=m`), seq 05 first 600 scans
   (before the timing patch). FasterGICP results vary slightly between runs (seq 04: 1.15 % then 1.09 %),
   the baseline is deterministic.

## Result

Default `docker run` (seq 04, scan-to-scan):

```
[demo] === fastergicp: seq 04, 271 scans, use_sampling=1 use_prob_kernal=1 use_scan2model=s res=0.15
[gicp] ave filter no 6233.21 53165.8
[demo] fastergicp: gicp.align() 141.4 ms/scan mean (134.6 ms/scan for scans > 50, where the filters act); wall time 46.9 s incl. I/O, voxelization and Xvfb viewer
[eval] frames=271 path_length=393.6 m end_point_error=9.85 m (2.50% of path)
[eval] KITTI translational error 1.09 %, rotational error 0.6561 deg/100m (43 segments)
[demo] === fast_gicp_baseline: seq 04, 271 scans, use_sampling=0 use_prob_kernal=0 use_scan2model=s res=0.15
[demo] fast_gicp_baseline: gicp.align() 173.1 ms/scan mean (176.6 ms/scan for scans > 50, where the filters act); wall time 52.1 s incl. I/O, voxelization and Xvfb viewer
[eval] KITTI translational error 1.15 %, rotational error 0.6134 deg/100m (43 segments)
[demo] RESULT: PASS (KITTI seq 04: FasterGICP t_err 1.09 % < 3.0 %, baseline 1.15 %)
```

| run | FasterGICP t_err / r_err | baseline t_err / r_err | align ms/scan (scans > 50) |
|---|---|---|---|
| seq 04 scan-to-scan | 1.09 % / 0.66 deg/100m | 1.15 % / 0.61 | 135 vs 177 (1.31x) |
| seq 04 scan-to-model (`MATCHING=m`) | 1.26 % / 0.78 | 1.31 % / 0.81 | 431 vs 488 (1.13x) |
| seq 05, 600 scans, scan-to-scan | 1.30 % / 0.98 | 1.34 % / 1.06 | wall 138 vs 157 ms/scan |

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/SLAMWang__fasterGICP.git
cd SLAMWang__fasterGICP
docker build -t osrr/slamwang__fastergicp:demo .
mkdir -p kitti && chmod 777 kitti     # container user is uid 1000; scans are fetched on first run (~0.5 GB)
docker run --rm --cpus=3 -v "$PWD/kitti:/data" osrr/slamwang__fastergicp:demo
docker run --rm --cpus=3 -v "$PWD/kitti:/data" -e MATCHING=m osrr/slamwang__fastergicp:demo    # scan-to-model
docker run --rm --cpus=3 -v "$PWD/kitti:/data" -e SEQ=05 -e MAX_FRAMES=600 osrr/slamwang__fastergicp:demo
```

The public KITTI raw mirror is slow (0.5-1 MB/s): seq 04 takes about 15 min to fetch.

## Limitations / notes

- The paper PDF was not available here, so the paper's KITTI table and speed figures were not compared;
  only the claim "faster at similar accuracy than fast_gicp" was checked, on the same code with the filters
  toggled. The speed-up seen (1.13-1.31x on 3 threads) is modest; the filters drop ~12 % of source points
  per scan in scan-to-scan mode.
- Only seq 04 (full) and the first 600 scans of seq 05 were run; the full 00-10 sequences are 11-22 GB
  raw zips each.
- Scan-to-model ran at ~0.4 s/scan on 3 threads, not real time on this CPU budget.
- FasterGICP runs are not repeatable bit for bit (`rand()` in OpenMP loops): seq 04 gave 1.15 % and 1.09 %.
- The trajectory uses kitti.cpp's hard-coded velo->cam matrix (2011_10_03 calibration) for every sequence.
- The CUDA path was not built (nvbio not in the repo; not used by `gicp_kitti`). CPU only.

## Reviewer note (2026-12-17)

Partial is correct: FasterGICP runs on KITTI seq 04 and the first 600 scans of seq 05 and is 1.13-1.31x faster than the same code with both filters off at similar drift, but the paper's tables (full sequences 00-10, its timing) were not checked, and the comparison is our own baseline on 3 threads. Verified in the source: src/kitti.cpp declares `gt_pose_path` (line 110) but never reads it from settings, then passes it to `load_pose_kitti` (line 142); the acceptance-rejection filters use `rand()` (fast_gicp_impl.hpp:236 and 424), so filtered runs are not bit-reproducible. The fixed 2011_10_03 velo-to-cam calibration for all sequences is upstream behaviour and is kept.
