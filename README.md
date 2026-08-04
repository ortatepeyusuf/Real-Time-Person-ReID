# Real-Time Person Re-Identification with OSNet, FAISS, and Kalman Filtering

A real-time, webcam-based person re-identification prototype that combines **RetinaNet** for person detection, **OSNet** for appearance feature extraction, **FAISS** for identity matching, and a **Kalman filter** for short-term bounding-box prediction when a detection is temporarily missed.

The application captures frames from a webcam, detects a person, extracts a normalized 512-dimensional appearance embedding, and searches an in-memory FAISS gallery. A new identity is created when no sufficiently similar embedding exists; otherwise, the closest stored identity is reused. To reduce interruptions caused by brief detection losses, the Kalman filter can estimate the target's bounding box for up to three consecutive frames.

## Features

- Real-time webcam input with OpenCV
- Person detection with a pretrained RetinaNet ResNet-50-FPN model
- RetinaNet classification head reduced to the COCO `person` class
- Configurable detection and identity-similarity thresholds
- 512-dimensional OSNet appearance embeddings
- L2-normalized feature vectors and cosine-similarity matching with FAISS
- In-memory identity assignment
- Constant-velocity Kalman filtering for short-term bounding-box prediction
- Automatic CUDA usage when PyTorch detects a compatible GPU
- Reproducible container setup with Dockerfile and Docker Compose
- Linux webcam and X11 forwarding support from containers

## Processing Pipeline

```text
Webcam frame
    -> RetinaNet person detection
    -> Detection found?
       -> Yes: update the Kalman filter with (cx, cy, width, height)
       -> No: predict the bounding box for up to three consecutive frames
    -> Crop the detected or predicted region
    -> OSNet preprocessing and feature extraction
    -> L2-normalized 512-D embedding
    -> FAISS nearest-neighbor search
    -> Reuse an identity or create a new one
    -> Draw the bounding box, identity, and detection score
    -> Display the processed frame
```

The current real-time loop tracks one target at a time and uses the first accepted detection returned for a frame. It is not a multi-object tracker.

## Main Components

### RetinaNet detector

`model.py` provides the `RetinaNetDetector` class. It loads TorchVision's pretrained RetinaNet model with a ResNet-50-FPN backbone and retains the pretrained classifier channels associated with the COCO person class.

The detector:

- selects CUDA when available and otherwise uses the CPU;
- accepts NumPy arrays and PyTorch tensors;
- applies the preprocessing associated with the default pretrained weights;
- performs inference without gradient tracking;
- removes predictions below the configured detection threshold; and
- reports detector-only inference time and estimated FPS.

The filtered output has the following structure:

```python
{
    "boxes": Tensor[N, 4],
    "labels": Tensor[N],
    "scores": Tensor[N]
}
```

Each bounding box uses the `[x1, y1, x2, y2]` format. Inference measurements are returned alongside the predictions:

```python
predictions, (inference_time, fps) = detector.predict(image)
```

The reported FPS covers RetinaNet inference only. Camera capture, Kalman filtering, OSNet inference, FAISS search, and visualization are not included.

### Kalman filter

`KalmanFilter.py` implements a linear Kalman filter using NumPy. The application represents a tracked bounding box with an eight-element state vector:

```text
X = [cx, cy, width, height, vx, vy, vwidth, vheight]^T
```

The detector supplies the four-element measurement vector:

```text
Z = [cx, cy, width, height]^T
```

When a detection is available, the filter first predicts the next state and then corrects it with the new measurement. When a detection is missed, it performs prediction only. The constant-velocity transition model uses `elapsed_time` to update position and bounding-box size from their corresponding rates of change.

In `main.py`, Kalman predictions are used for a maximum of three consecutive missed frames. Detected boxes are drawn in red, while predicted boxes are drawn in green.

### OSNet feature extractor

`OSNet_Extractor.py` builds an `osnet_x1_0` model with `torchreid` and loads the checkpoint specified by `EXTRACTOR_PATH`. Each person crop is:

1. converted from BGR to RGB;
2. resized to `256 x 128` pixels;
3. converted to a tensor;
4. normalized with ImageNet mean and standard deviation; and
5. passed through OSNet in evaluation mode.

The resulting feature vector is L2-normalized before matching. The extractor supports single-image and batch inference and accepts NumPy arrays or PIL images.

### FAISS identity gallery

The in-memory gallery uses an exact inner-product index wrapped with explicit integer IDs:

```python
faiss.IndexIDMap(faiss.IndexFlatIP(EXTRACTED_DIM))
```

Because OSNet embeddings are L2-normalized, the inner product is equivalent to cosine similarity:

```text
cosine_similarity(q, g) = q . g
```

Identity assignment follows these rules:

- the first embedding creates `id0`;
- a best score below `SIMILARITY_THRESHOLD` creates a new identity; and
- a best score equal to or above the threshold reuses the matching FAISS identity.

The gallery is stored only in memory and is reset whenever the application restarts.

## Project Structure

```text
.
├── main.py                         # Webcam loop and pipeline orchestration
├── model.py                        # RetinaNet person detector
├── OSNet_Extractor.py              # OSNet loading and feature extraction
├── KalmanFilter.py                 # Bounding-box prediction and correction
├── models/
│   ├── osnet_x1_0_imagenet.pth     # OSNet checkpoint                 
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Application image definition
├── compose.yaml                    # GPU, webcam, environment, and X11 setup
├── .gitignore
└── README.md
```

## Configuration

The application reads its runtime configuration from environment variables. Create a `.env` file in the project root:

```dotenv
EXTRACTOR_PATH=/app/models/osnet_x1_0_imagenet.pth
EXTRACTED_DIM=512
THRESHOLD=0.7
SIMILARITY_THRESHOLD=0.7
```

| Variable | Purpose | Typical value |
| --- | --- | --- |
| `EXTRACTOR_PATH` | Path to the OSNet checkpoint | `/app/models/osnet_x1_0_imagenet.pth` in Docker |
| `EXTRACTED_DIM` | OSNet embedding size used to create the FAISS index | `512` |
| `THRESHOLD` | Minimum RetinaNet confidence accepted as a detection | `0.7` |
| `SIMILARITY_THRESHOLD` | Minimum similarity required to reuse an existing identity | `0.7` |

The `.env` file is ignored by Git. For a native Python run, change `EXTRACTOR_PATH` to the host path of the checkpoint, for example `./models/osnet_x1_0_imagenet.pth`.

## Requirements

- Linux desktop session with X11 for the OpenCV preview window
- A webcam available as `/dev/video0`
- Docker with the Compose plugin, or Python with the packages in `requirements.txt`
- Optional for GPU execution: an NVIDIA GPU, a compatible NVIDIA driver, and NVIDIA Container Toolkit

## Run with Docker Compose

The included `compose.yaml` builds the local `Dockerfile`, tags the result as `ortatepeyusuf/reid:gpu`, loads `.env`, exposes `/dev/video0`, forwards the X11 socket, enables an interactive terminal, uses host networking, and requests access to all available NVIDIA GPUs.

Because the Compose configuration includes `gpus: all`, NVIDIA Container Toolkit must be installed and configured on the host.

1. Clone the repository and enter its directory:

   ```bash
   git clone https://github.com/ortatepeyusuf/Real-Time-Person-ReID.git
   cd Real-Time-Person-ReID
   ```

2. Create the `.env` file shown in the [Configuration](#configuration) section.

3. Allow the container's root user to connect to the local X server:

   ```bash
   xhost +SI:localuser:root
   ```

4. Build the image and start the application:

   ```bash
   docker compose up --build
   ```

5. Press `q` in the OpenCV window to exit. Stop and remove the Compose resources with:

   ```bash
   docker compose down
   ```

Afterward, the temporary X server permission can be revoked:

```bash
xhost -SI:localuser:root
```

## Run with Prebuilt Docker Images

Prebuilt images are available on Docker Hub:

- `ortatepeyusuf/reid:cpu` for CPU-only inference
- `ortatepeyusuf/reid:gpu` for NVIDIA GPU inference

Both commands require the `.env` file described above.

### CPU

```bash
docker pull ortatepeyusuf/reid:cpu

docker run -it --rm \
  --env-file .env \
  --device=/dev/video0:/dev/video0 \
  --network=host \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  ortatepeyusuf/reid:cpu
```

### NVIDIA GPU

```bash
docker pull ortatepeyusuf/reid:gpu

docker run -it --rm \
  --gpus all \
  --env-file .env \
  --device=/dev/video0:/dev/video0 \
  --network=host \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  ortatepeyusuf/reid:gpu
```

## Run Locally

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Export the variables using host-accessible paths and start the application:

```bash
export EXTRACTOR_PATH="./models/osnet_x1_0_imagenet.pth"
export EXTRACTED_DIM="512"
export THRESHOLD="0.7"
export SIMILARITY_THRESHOLD="0.7"
python3 main.py
```

Press `q` in the preview window to stop the application.


## References

1. [Deep-Person-ReID / Torchreid](https://github.com/KaiyangZhou/deep-person-reid)
2. [Omni-Scale Feature Learning for Person Re-Identification](https://arxiv.org/abs/1905.00953)
3. [FAISS](https://github.com/facebookresearch/faiss)
4. [TorchVision RetinaNet](https://pytorch.org/vision/stable/models/retinanet.html)
5. [Docker Compose](https://docs.docker.com/compose/)
