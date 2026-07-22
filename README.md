# YOLO-OSNet Re-ID Matching

A real-time person re-identification and object matching pipeline that uses YOLO for detection and OSNet for feature extraction and similarity-based Re-ID matching.

## Re-Identification (Re-ID)

Re-Identification, or Re-ID, refers to the process of matching and recognizing an object or person that has previously been detected and assigned an identity. When the object leaves the camera's field of view and later re-enters the same camera view, or appears in the field of view of a different camera, the system attempts to match it again with the same identity.

In this project, Re-ID is used to compare detected crops by extracting deep feature vectors and measuring their similarity. The aim is not only to detect an object in the current frame, but also to determine whether it corresponds to an object that was detected in previous frames or stored in the gallery.

## Re-ID Processing Steps

### 1. Bounding Box Cropping

Re-ID does not work independently from an object detection model. It is fed by a detector. When the main detection model determines the coordinates of the target object, only the region containing that object is cropped from the original image at the pixel level.

The cropped image is then resized to a standard input size so that it is compatible with the input layer of the Re-ID model.

### 2. Feature Extraction

The cropped image is passed as input to a neural network trained for Re-ID. This network does not directly classify the image as a fixed identity during inference. Instead, it converts visual information such as color, texture, and geometric appearance into a numerical feature vector.

This feature vector represents the visual appearance of the detected object or person.

### 3. Similarity Metrics

When a feature vector is generated for a newly detected target, it is compared with previously stored feature vectors in the system memory or gallery.

The mathematical relationship between two vectors is usually measured with metrics such as:

- Cosine Similarity
- Euclidean Distance

If the vectors are close or highly similar, the two detections are likely to represent the same object or person.

### 4. Matching and Optimization

When the system has multiple new detections and multiple old identities, the matching problem becomes more complex. Similarity scores between vectors can be placed into a cost matrix. Then, optimization techniques can be used to assign the most suitable previous identities to the newly detected objects in a mathematically optimal way.

In the current implementation, the matching logic is based on feature similarity between the current crop and gallery features.

## Selected Re-ID Architecture: OSNet

The selected Re-ID architecture is OSNet, which stands for Omni-Scale Network.

OSNet is a CNN architecture designed for omni-scale feature learning. Its main purpose is to solve the instance-level matching problem in Re-ID. During this process, the network learns both homogeneous-scale and heterogeneous-scale features.

This is the main point where OSNet differs from many other architectures. The model attempts to learn not only single-scale features, but also combinations of features from different scales.

## Omni-Scale Residual Block

The most important part of OSNet is not only the full network structure, but the omni-scale residual block that is repeatedly used inside the network.

The general residual structure can be represented as:

```text
Y = X + x_residual
```

Where:

- `X`: input feature map to the block
- `x_residual`: residual feature learned inside the block
- `Y`: output feature map

The purpose of the residual connection is to carry the input information directly to the output, make training easier, and help small-scale information transfer more effectively to later layers.

## Multi-Stream Structure

An OSNet block contains multiple streams. Each stream has a different receptive field size. This allows the model to extract features at different spatial scales.

In Re-ID, this is important because discriminative information can appear at different scales:

- Small-scale details such as shoes, logos, or accessories
- Medium-scale details such as upper-body clothing or bags
- Large-scale details such as the full body appearance
- Mixed-scale details such as a specific logo on a specific shirt

OSNet learns these scale-dependent features inside the same block.

## Lite 3x3 Convolution

Instead of using a standard 3x3 convolution, OSNet uses a lighter structure called Lite 3x3 convolution.

This structure is based on two operations:

- Pointwise convolution
- Depthwise convolution

### Depthwise Convolution

In depthwise convolution, a separate convolution filter is applied to each input channel. Unlike standard convolution, a single filter does not look at all channels at once.

For example, assume the input has the shape:

```text
H x W x 64
```

and the kernel size is:

```text
3 x 3
```

In this case, 64 separate filters are used, and each filter works only on its own channel. The number of parameters becomes:

```text
3 x 3 x 64 = 576
```

The output channel count is still 64. However, depthwise convolution does not exchange information between channels, so it is not sufficient by itself.

### Pointwise Convolution

Pointwise convolution is a 1x1 convolution. Its main role is to combine the channels processed by depthwise convolution and produce new meaningful channels.

In short:

```text
Depthwise convolution extracts spatial features.
Pointwise convolution learns channel relationships.
```

Compared with standard convolution, this structure significantly reduces the number of parameters and the computational cost. This is one of the main ideas behind lightweight architectures such as MobileNet, and it also makes OSNet more suitable for embedded and mobile devices compared with heavier alternatives.

## Unified Aggregation Gate (AG)

Another important component of OSNet is the Unified Aggregation Gate, abbreviated as AG.

The role of AG is to dynamically combine features coming from different streams. OSNet assigns different weights to each channel of each stream.

The aggregation can be represented as:

```text
x_residual = sum from t=1 to T of G(x_t) ⊙ x_t
```

Where:

- `G(x_t)`: channel weights generated by the aggregation gate
- `⊙`: channel-wise multiplication, also known as the Hadamard product
- `x_t`: feature output of the t-th stream

This means that, for each input image, the model recalculates which scale is more important. Therefore, OSNet does not use a fixed scale combination for all inputs. Instead, it dynamically selects and combines scale information depending on the current image.

## Re-ID Training and Inference

The Re-ID process consists of two main stages:

## 1. Training

During training, the process can be represented as:

```text
Person Image -> OSNet -> FC + Softmax -> Identity Class
```

Cross entropy is used as the loss function. During training, a classification layer is added on top of the model. Each identity in the training dataset is treated as a separate class.

However, during testing or inference, the main output is not the identity classification result. The important output is the feature vector extracted by OSNet.

## 2. Inference and Matching

During feature extraction, the image is passed through OSNet. A 512-dimensional feature vector is extracted from the final fully connected layer.

The model is trained in such a way that feature vectors belonging to visually similar objects or people become mathematically closer to each other.

For a query image, a feature vector is extracted:

```text
fq
```

For every gallery image, another feature vector is extracted:

```text
fg
```

Then, the distance or similarity between the query vector and each gallery vector is calculated.

When using L2 distance:

```text
d(fq, fg) = ||fq - fg||^2
```

If the distance is smaller, the images are more similar. The gallery item with the smallest distance is considered the most likely match.

In similarity-based matching, a larger similarity score indicates a more likely match.

## Evaluation Metrics

Two common metrics are used in Re-ID evaluation:

### Rank-1 Accuracy

Rank-1 Accuracy measures whether the top-ranked gallery result for a query image is correct.

### mAP (mean Average Precision)

mAP evaluates the quality of the ranking over all relevant gallery results, not only the first result.

## General OSNet Architecture Flow

The general OSNet architecture follows these steps:

1. Initial convolution layer  
   A 7x7 convolution is applied. Low-level features are extracted.

2. Max pooling  
   The spatial size is reduced while the channel count is preserved.

3. Omni-scale residual bottleneck stages  
   The model starts learning meaningful part-level and multi-scale features.

4. Transition layers  
   1x1 convolution and average pooling are applied.

5. Final convolution  
   Higher-level features are learned.

6. Global average pooling  
   Spatial information is summarized into a compact representation.

7. Fully connected layer  
   The final feature representation is produced.

Final output:

```text
512-dimensional feature vector
```

## OSNet and Other Re-ID Models

Many Re-ID models directly use general-purpose CNN backbones such as ResNet. These models were originally designed for general object classification tasks such as ImageNet classification.

However, Re-ID is different because it is an instance-level recognition problem. The goal is not only to determine whether an object belongs to a known class. The goal is to determine whether the detected object is the same object that appeared in previous frames or in another camera view.

### ResNet-Based Re-ID Models

ResNet-based models are powerful general feature extractors, but they are not originally designed specifically for omni-scale Re-ID matching. They can be heavier and may contain more parameters compared with OSNet.

### Part-Based Re-ID Models

Part-based Re-ID models extract features from different body or object parts. This can improve local feature representation. However, focusing too much on local parts can weaken the global context.

OSNet handles this problem by learning multi-scale features inside its blocks through different receptive fields.

### Lightweight Re-ID with Depthwise Separable Convolution

Because OSNet uses depthwise separable convolution, it significantly reduces parameter count and computational cost. This makes it more suitable for edge devices, embedded systems, and real-time applications.

## Project Pipeline

The current project uses the following general pipeline:

```text
Input Frame
    -> YOLO Detection
    -> Bounding Box Crop
    -> OSNet Feature Extraction
    -> Gallery Feature Comparison
    -> Similarity-Based Re-ID Matching
    -> Identity Assignment
```

The detector is responsible for finding objects or people in the frame. OSNet is responsible for extracting the appearance feature vector from each crop. The matching logic compares the extracted feature vector with stored gallery features.

## References

1. https://github.com/KaiyangZhou/deep-person-reid
2. https://arxiv.org/abs/1905.00953
