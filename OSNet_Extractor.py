import torch
import torchreid
import numpy as np
import cv2

from PIL import Image
from torchvision import transforms


class OSNetFeatureExtractor:

    def __init__(
        self,
        model_name="osnet_x1_0",
        checkpoint_path=None,
        device=None,
        image_size=(256, 128),
        normalize_feature=True,
        pretrained=True,
        num_classes=1000
    ):
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.image_size = image_size
        self.normalize_feature = normalize_feature

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = self._build_model(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained if checkpoint_path is None else False
        )

        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)

        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = self._build_transform()

    def _build_model(self, model_name, num_classes, pretrained):

        model = torchreid.models.build_model(
            name=model_name,
            num_classes=num_classes,
            pretrained=pretrained
        )

        return model

    def _load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif "model" in checkpoint:
                state_dict = checkpoint["model"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        cleaned_state_dict = {}

        for key, value in state_dict.items():
            if key.startswith("module."):
                key = key[7:]

            cleaned_state_dict[key] = value

        missing_keys, unexpected_keys = self.model.load_state_dict(
            cleaned_state_dict,
            strict=False
        )

        if len(missing_keys) > 0:
            print("[OSNet] Missing keys:")
            for key in missing_keys[:10]:
                print("  ", key)
            if len(missing_keys) > 10:
                print(f"  ... toplam {len(missing_keys)} missing key")

        if len(unexpected_keys) > 0:
            print("[OSNet] Unexpected keys:")
            for key in unexpected_keys[:10]:
                print("  ", key)
            if len(unexpected_keys) > 10:
                print(f"  ... toplam {len(unexpected_keys)} unexpected key")

    def _build_transform(self):

        transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        return transform

    def _prepare_image(self, image, input_format="BGR"):

        if image is None:
            raise ValueError("Görüntü None geldi.")

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if not isinstance(image, np.ndarray):
            raise TypeError(
                "Görüntü tipi desteklenmiyor. NumPy array veya PIL Image vermelisin."
            )

        if image.size == 0:
            raise ValueError("Boş crop geldi. Bbox koordinatlarını kontrol et.")

        if len(image.shape) != 3:
            raise ValueError(
                f"Görüntü 3 kanallı olmalı. Gelen shape: {image.shape}"
            )

        if image.shape[2] != 3:
            raise ValueError(
                f"Görüntü 3 kanallı olmalı. Gelen kanal sayısı: {image.shape[2]}"
            )

        if input_format.upper() == "BGR":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif input_format.upper() == "RGB":
            pass
        else:
            raise ValueError("input_format sadece 'BGR' veya 'RGB' olabilir.")

        pil_image = Image.fromarray(image)

        return pil_image.convert("RGB")

    def extract(self, image, input_format="BGR"):

        pil_image = self._prepare_image(image, input_format=input_format)

        tensor = self.transform(pil_image)
        tensor = tensor.unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            feature = self.model(tensor)

        feature = feature.detach().cpu().numpy().flatten()

        if self.normalize_feature:
            feature = self._l2_normalize(feature)

        return feature

    def extract_batch(self, images, input_format="BGR"):

        if images is None or len(images) == 0:
            return np.empty((0,))

        tensors = []

        for image in images:
            pil_image = self._prepare_image(image, input_format=input_format)
            tensor = self.transform(pil_image)
            tensors.append(tensor)

        batch_tensor = torch.stack(tensors, dim=0)
        batch_tensor = batch_tensor.to(self.device)

        with torch.no_grad():
            features = self.model(batch_tensor)

        features = features.detach().cpu().numpy()

        if self.normalize_feature:
            features = self._l2_normalize_batch(features)

        return features

    def similarity(self, feature1, feature2):

        if feature1 is None or feature2 is None:
            raise ValueError("feature1 veya feature2 None olamaz.")

        feature1 = np.asarray(feature1)
        feature2 = np.asarray(feature2)

        if self.normalize_feature:
            return float(np.dot(feature1, feature2))

        feature1 = self._l2_normalize(feature1)
        feature2 = self._l2_normalize(feature2)

        return float(np.dot(feature1, feature2))

    def _l2_normalize(self, feature):

        norm = np.linalg.norm(feature)

        if norm < 1e-12:
            return feature

        return feature / norm

    def _l2_normalize_batch(self, features):

        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)

        return features / norms

    def get_device(self):

        return self.device

    def get_model(self):
        return self.model
        