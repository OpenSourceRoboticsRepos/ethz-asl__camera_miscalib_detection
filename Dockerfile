# Learning Camera Miscalibration Detection (ICRA 2020): CPU demo.
#
#   docker build -t osrr/ethz-asl__camera_miscalib_detection:demo .
#   docker run --rm osrr/ethz-asl__camera_miscalib_detection:demo
#
# The authors released no trained network. docker/run_demo.sh <network.npz> adds the prediction step
# with a network packed by docker/pack_network.py. Training and full evaluation: docker/Dockerfile.train.
FROM python:3.7-slim-bullseye

# The versions of the paper's time; the README asks for TensorFlow 1.13.1.
RUN pip install --no-cache-dir numpy==1.16.6 protobuf==3.20.3 h5py==2.10.0 tensorflow==1.13.1 \
        opencv-python-headless==4.1.2.30 pandas==0.25.3 scikit-learn==0.21.3 scipy==1.3.3 matplotlib==3.1.3 \
    && pip install --no-cache-dir --no-deps carnivalmirror==0.6.2

# OpenCV needs glib. The security archive of bullseye no longer has its file, so take the main one.
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0/bullseye && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/camera_miscalib_detection
# 40 images of KITTI raw (45 MB, CC BY-NC-SA 3.0) of the four test days
COPY docker/fetch_kitti.py docker/demo_frames.txt /opt/fetch/
RUN python /opt/fetch/fetch_kitti.py /opt/kitti frames /opt/fetch/demo_frames.txt
COPY . /opt/camera_miscalib_detection

ENV PYTHONPATH=/opt/camera_miscalib_detection PYTHONWARNINGS=ignore TF_CPP_MIN_LOG_LEVEL=2 KITTI=/opt/kitti
RUN useradd -m -u 1000 demo
USER demo
CMD ["python", "docker/demo.py"]
