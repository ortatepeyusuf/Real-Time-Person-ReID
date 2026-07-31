# Real-Time Person Re-Identification with OSNet and FAISS

A webcam-based person re-identification prototype that combines **RetinaNet** for object detection, **OSNet** for appearance feature extraction, and **FAISS** for fast similarity search and identity assignment.

The system processes each camera frame, filters detections using a configurable confidence threshold, extracts a 512-dimensional embedding from every accepted detection crop, and compares it with an in-memory gallery. If the best similarity score is below the Re-ID threshold, a new identity is created; otherwise, the closest existing identity is reused.

## Pipeline

```text
Webcam frame
    -> RetinaNet detection
    -> Confidence-based prediction filtering
    -> Bounding-box crop
    -> OSNet preprocessing and feature extraction
    -> L2-normalized 512-D embedding
    -> FAISS nearest-neighbor search
    -> Existing identity or new identity
    -> Inference time and FPS calculation
    -> Annotated video frame
```

## Main Components

### RetinaNet detector

`model.py` provides a reusable `RetinaNetDetector` class built around TorchVision's pretrained RetinaNet with a ResNet-50-FPN backbone. The detector:

- automatically selects CUDA when available and otherwise uses the CPU;
- accepts both NumPy arrays and PyTorch tensors;
- applies the preprocessing associated with the default pretrained weights;
- performs inference without gradient tracking;
- filters predictions using a configurable confidence threshold;
- returns bounding boxes, class labels, and confidence scores;
- measures model inference time and estimated FPS; and
- provides basic model information such as its name, backbone, and parameter count.

The filtered prediction result has the following structure:

```python
{
    "boxes": Tensor[N, 4],
    "labels": Tensor[N],
    "scores": Tensor[N]
}
```

Each bounding box uses the `[x1, y1, x2, y2]` format. The box, label, and score at the same index belong to the same detection.

The detector also returns runtime measurements:

```python
predictions, (inference_time, fps) = detector.predict(image)
```

`inference_time` is measured in seconds, while `fps` is calculated as `1 / inference_time`. This represents detector-only performance and does not include camera capture, OSNet inference, FAISS search, or visualization.

### OSNet feature extractor

`OSNet_Extractor.py` builds an `osnet_x1_0` model through `torchreid` and can load a local checkpoint. Each crop is:

1. converted from BGR to RGB;
2. resized to `256 x 128` pixels;
3. converted to a tensor;
4. normalized with ImageNet mean and standard deviation; and
5. passed through OSNet in evaluation mode.

The resulting 512-dimensional feature vector is L2-normalized before matching. The extractor supports both single-image and batch inference and accepts either NumPy arrays or PIL images.

### FAISS identity gallery

The gallery is implemented as:

```python
faiss.IndexIDMap(faiss.IndexFlatIP(512))
```

`IndexFlatIP` performs exact inner-product search, while `IndexIDMap` associates each stored embedding with an explicit integer identity. Because the embeddings are L2-normalized, their inner product is equivalent to cosine similarity:

```text
cosine_similarity(q, g) = q . g
```

For every detected crop:

- an empty gallery creates `id0`;
- a best similarity below `0.7` creates a new identity; and
- a best similarity equal to or above `0.7` reuses the returned FAISS identity.

## Project Structure

```text
.
├── main.py                 # Webcam loop, Re-ID matching, and visualization
├── model.py                # RetinaNetDetector implementation
├── OSNet_Extractor.py      # OSNet loading and feature extraction
├── models/
│   └── osnet_x1_0_imagenet.pth
├── Dockerfile              # Container image definition
├── .dockerignore           # Files excluded from the container build context
└── README.md
```

## Requirements

- Python 3.9 or later
- PyTorch
- TorchVision
- Torchreid / deep-person-reid
- FAISS
- OpenCV
- NumPy
- Pillow
- A webcam
- Optional: a CUDA-compatible GPU

## Run with Docker

Prebuilt Docker images are available on Docker Hub:

- `ortatepeyusuf/reid:cpu` for CPU-only inference;
- `ortatepeyusuf/reid:gpu` for NVIDIA GPU inference.

The commands below expose the host webcam (`/dev/video0`) to the container and forward the host X11 display so that the OpenCV preview window is visible. They are intended for a Linux desktop session with Docker installed.

### CPU image

Pull and run the CPU image:

```bash
docker pull ortatepeyusuf/reid:cpu

docker run -it --rm \
  --device=/dev/video0:/dev/video0 \
  --net=host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  ortatepeyusuf/reid:cpu
```

### GPU image

For the GPU image, install the NVIDIA driver and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the host first. Then pull and run the image:

```bash
docker pull ortatepeyusuf/reid:gpu

docker run -it --rm \
  --gpus all \
  --device=/dev/video0:/dev/video0 \
  --net=host \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  ortatepeyusuf/reid:gpu
```

Press `q` in the OpenCV preview window to stop the application. If the window cannot connect to the display, allow the container's root user to access the X server before running either command:

```bash
xhost +SI:localuser:root
```

## References

1. [Deep-Person-ReID / Torchreid](https://github.com/KaiyangZhou/deep-person-reid)
2. [Omni-Scale Feature Learning for Person Re-Identification](https://arxiv.org/abs/1905.00953)
3. [FAISS](https://github.com/facebookresearch/faiss)
4. [TorchVision RetinaNet](https://pytorch.org/vision/stable/models/retinanet.html)
