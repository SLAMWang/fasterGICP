# FasterGICP (Wang et al., "FasterGICP: Acceptance-Rejection Sampling Based 3D Lidar Odometry", RA-L 2022)
# Ubuntu 18.04 (PCL 1.8, OpenCV 3.2: src/ includes <opencv/cv.h>), CPU only.
#
# Build:   docker build -t fastergicp .
#
# Demo (headless): runs the upstream KITTI program (build/gicp_kitti) on KITTI odometry seq 04 twice,
# FasterGICP (both acceptance-rejection filters on) and the fast_gicp baseline (both off), and evaluates the
# trajectories with the KITTI odometry metric; ends with "[demo] RESULT: PASS|FAIL".
# If /data/<SEQ>/velodyne is empty, the Velodyne scans (~0.5 GB for seq 04) are extracted with HTTP range
# requests from the public KITTI raw-data mirror, plus the odometry ground-truth poses. The container runs as
# uid 1000, so the mounted directory must be writable by it when data are fetched (read-only is fine after).
#          docker run --rm -v "$PWD/kitti:/data" fastergicp
#          docker run --rm -v "$PWD/kitti:/data" -e SEQ=05 -e MAX_FRAMES=600 fastergicp
#          docker run --rm -v "$PWD/kitti:/data" -e MATCHING=m fastergicp        # scan-to-model matching
#          docker run --rm -v "$PWD/kitti:/data" -v "$PWD/out:/out" -e GICP_OUT=/out fastergicp
#
# Build-time fix (upstream files are not edited, the copy in the image is): src/kitti.cpp never assigns
# gt_pose_path, so the ground-truth file is not read and transpose.at(i) throws std::out_of_range on the
# first scan; the image adds `fs["gt_pose_path"]>>gt_pose_path;` so the path comes from settings.txt.
# The time of each gicp.align() call (already measured by kitti.cpp, never printed) is printed to stderr as
# "[align_ms] <scan> <ms>" so that the registration time can be compared without I/O and the viewer.
# gicp_kitti opens a PCLVisualizer window for the trajectory, so it runs under Xvfb.

FROM ubuntu:18.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libpcl-dev libopencv-dev libeigen3-dev libboost-all-dev \
        xvfb xauth libgl1-mesa-dri python3 python3-numpy ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY . /opt/fastergicp
WORKDIR /opt/fastergicp
RUN sed -i 's|^\(\s*fs\["save_path"\]>>save_path;.*\)$|\1\n    fs["gt_pose_path"]>>gt_pose_path;|' src/kitti.cpp \
    && grep -q 'fs\["gt_pose_path"\]' src/kitti.cpp \
    && sed -i 's|^\(\s*double end = omp_get_wtime();\)$|\1 std::cerr << "[align_ms] " << i << " " << (end - start) * 1e3 << std::endl;|' src/kitti.cpp \
    && grep -q 'align_ms' src/kitti.cpp \
    && mkdir -p build && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release \
    && make -j3 \
    && chmod +x /opt/fastergicp/docker/*.sh /opt/fastergicp/docker/*.py

RUN useradd -m -u 1000 gicp && mkdir -p /data && chown gicp /data
ENV KITTI_DATA=/data
USER gicp
CMD ["/opt/fastergicp/docker/run_demo.sh"]
