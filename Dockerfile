# OCC-VO (ICRA 2024): registration and mapping on saved 3D semantic occupancy, CPU only.
#
# Build (downloads the authors' MIT-licensed Open3D wheel, 83 MB, from their public Drive folder):
#   docker build -t occvo:demo .
# Demo on the 3 bundled scenes (a few minutes):
#   docker run --rm --init --network none occvo:demo
# All 150 nuScenes validation scenes (464 MB download, 4 GB unpacked):
#   bash docker/fetch_data.sh <data>
#   mkdir -p <out> && docker run --rm --init --network none --user "$(id -u):$(id -g)" \
#     -v <data>:/data:ro -v <out>:/out occvo:demo \
#     bash docker/run_demo.sh /data/tpv /data/gt_sample /out
FROM python:3.8-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libgl1 libglib2.0-0 libgomp1 libusb-1.0-0 libx11-6 \
 && rm -rf /var/lib/apt/lists/*

# numpy < 1.24: OCC_VO.py uses np.bool. evo 1.26.0 needs rosbags < 0.9.16 (rosbags.serde.serdes).
RUN pip install --no-cache-dir numpy==1.23.5 evo==1.26.0 rosbags==0.9.15 \
 && evo_ape kitti --help > /dev/null

ARG WHEEL=open3d-0.15.2+f17d4d20-cp38-cp38-manylinux_2_31_x86_64.whl
RUN curl -fsSL --retry 3 -o "/tmp/${WHEEL}" \
      "https://drive.usercontent.google.com/download?id=10Yos6AnEX4yqyE4lhVK92_yH1d_kInfL&export=download&confirm=t" \
 && echo "18013e471b05ba910a0251ac08e30b59ee42bc46579bff818fadfcf4dfb0788e  /tmp/${WHEEL}" | sha256sum -c - \
 && pip install --no-cache-dir "/tmp/${WHEEL}" numpy==1.23.5 \
 && rm "/tmp/${WHEEL}"

WORKDIR /opt/occ-vo
COPY . .
ENV OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl HOME=/tmp
USER nobody
CMD ["bash", "docker/run_demo.sh"]
