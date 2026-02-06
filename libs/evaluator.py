from typing import Any, List, Sequence, Optional, Mapping, Text
from scipy import linalg
import numpy as np
import gc
import os

import torch
import torch.nn.functional as F

from torch_fidelity.feature_extractor_base import FeatureExtractorBase
from torch_fidelity.helpers import vassert
from torch_fidelity.feature_extractor_inceptionv3 import (
    BasicConv2d, InceptionA, InceptionB, InceptionC, InceptionD, InceptionE_1, InceptionE_2
)
from torch_fidelity.interpolate_compat_tensorflow import interpolate_bilinear_2d_like_tensorflow1x
from torch.utils.model_zoo import load_url as load_state_dict_from_url


# Note: Compared shasum and models should be the same.
FID_WEIGHTS_URL = 'https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth'


def _safe_torch_load(path: str):
    """torch.load with backward-compatible weights_only handling."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_inception_state_dict(inception_weights_path: str = ""):
    """
    Priority:
      1) if inception_weights_path exists -> load local
      2) else -> load from URL (will use torch hub cache if available)
    """
    if inception_weights_path:
        if os.path.isfile(inception_weights_path):
            return _safe_torch_load(inception_weights_path)
        raise FileNotFoundError(
            f"inception_weights_path is set but file not found: {inception_weights_path}"
        )

    # no local path, try url/cache
    try:
        return load_state_dict_from_url(FID_WEIGHTS_URL, progress=True)
    except Exception as e:
        raise RuntimeError(
            "Failed to load Inception weights from URL/cache. "
            "If your environment is offline, set config.eval.inception_weights_path "
            "to a local pt_inception-2015-12-05-6726825d.pth."
        ) from e


class FeatureExtractorInceptionV3(FeatureExtractorBase):
    INPUT_IMAGE_SIZE = 299

    def __init__(
            self,
            name,
            features_list,
            inception_weights_path: str = "",
            **kwargs,
    ):
        """
        InceptionV3 feature extractor for 2D RGB 24bit images.

        Args:
            name (str): Unique name of the feature extractor, must be the same as used in
                :func:`register_feature_extractor`.
            features_list (list): A list of the requested feature names.
            inception_weights_path (str): Optional local path for pt_inception weights.
        """
        super(FeatureExtractorInceptionV3, self).__init__(name, features_list)
        self.feature_extractor_internal_dtype = torch.float64

        self.Conv2d_1a_3x3 = BasicConv2d(3, 32, kernel_size=3, stride=2)
        self.Conv2d_2a_3x3 = BasicConv2d(32, 32, kernel_size=3)
        self.Conv2d_2b_3x3 = BasicConv2d(32, 64, kernel_size=3, padding=1)
        self.MaxPool_1 = torch.nn.MaxPool2d(kernel_size=3, stride=2)

        self.Conv2d_3b_1x1 = BasicConv2d(64, 80, kernel_size=1)
        self.Conv2d_4a_3x3 = BasicConv2d(80, 192, kernel_size=3)
        self.MaxPool_2 = torch.nn.MaxPool2d(kernel_size=3, stride=2)

        self.Mixed_5b = InceptionA(192, pool_features=32)
        self.Mixed_5c = InceptionA(256, pool_features=64)
        self.Mixed_5d = InceptionA(288, pool_features=64)
        self.Mixed_6a = InceptionB(288)
        self.Mixed_6b = InceptionC(768, channels_7x7=128)
        self.Mixed_6c = InceptionC(768, channels_7x7=160)
        self.Mixed_6d = InceptionC(768, channels_7x7=160)
        self.Mixed_6e = InceptionC(768, channels_7x7=192)

        self.Mixed_7a = InceptionD(768)
        self.Mixed_7b = InceptionE_1(1280)
        self.Mixed_7c = InceptionE_2(2048)
        self.AvgPool = torch.nn.AdaptiveAvgPool2d(output_size=(1, 1))

        self.fc = torch.nn.Linear(2048, 1008)

        state_dict = _load_inception_state_dict(inception_weights_path)
        self.load_state_dict(state_dict)

        self.to(self.feature_extractor_internal_dtype)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        vassert(torch.is_tensor(x) and x.dtype == torch.uint8, 'Expecting image as torch.Tensor with dtype=torch.uint8')
        vassert(x.dim() == 4 and x.shape[1] == 3, f'Input is not Bx3xHxW: {x.shape}')
        features = {}
        remaining_features = self.features_list.copy()

        x = x.to(self.feature_extractor_internal_dtype)

        x = interpolate_bilinear_2d_like_tensorflow1x(
            x,
            size=(self.INPUT_IMAGE_SIZE, self.INPUT_IMAGE_SIZE),
            align_corners=False,
        )

        x = (x - 128) / 128

        x = self.Conv2d_1a_3x3(x)
        x = self.Conv2d_2a_3x3(x)
        x = self.Conv2d_2b_3x3(x)
        x = self.MaxPool_1(x)

        if '64' in remaining_features:
            features['64'] = F.adaptive_avg_pool2d(x, output_size=(1, 1)).squeeze(-1).squeeze(-1)
            remaining_features.remove('64')
            if len(remaining_features) == 0:
                return features

        x = self.Conv2d_3b_1x1(x)
        x = self.Conv2d_4a_3x3(x)
        x = self.MaxPool_2(x)

        if '192' in remaining_features:
            features['192'] = F.adaptive_avg_pool2d(x, output_size=(1, 1)).squeeze(-1).squeeze(-1)
            remaining_features.remove('192')
            if len(remaining_features) == 0:
                return features

        x = self.Mixed_5b(x)
        x = self.Mixed_5c(x)
        x = self.Mixed_5d(x)
        x = self.Mixed_6a(x)
        x = self.Mixed_6b(x)
        x = self.Mixed_6c(x)
        x = self.Mixed_6d(x)
        x = self.Mixed_6e(x)

        if '768' in remaining_features:
            features['768'] = F.adaptive_avg_pool2d(x, output_size=(1, 1)).squeeze(-1).squeeze(-1).to(torch.float32)
            remaining_features.remove('768')
            if len(remaining_features) == 0:
                return features

        x = self.Mixed_7a(x)
        x = self.Mixed_7b(x)
        x = self.Mixed_7c(x)
        x = self.AvgPool(x)

        x = torch.flatten(x, 1)

        if '2048' in remaining_features:
            features['2048'] = x
            remaining_features.remove('2048')
            if len(remaining_features) == 0:
                return features

        if 'logits_unbiased' in remaining_features:
            x = x.mm(self.fc.weight.T)
            features['logits_unbiased'] = x
            remaining_features.remove('logits_unbiased')
            if len(remaining_features) == 0:
                return features

            x = x + self.fc.bias.unsqueeze(0)
        else:
            x = self.fc(x)

        features['logits'] = x
        return features

    @staticmethod
    def get_provided_features_list():
        return '64', '192', '768', '2048', 'logits_unbiased', 'logits'

    @staticmethod
    def get_default_feature_layer_for_metric(metric):
        return {
            'isc': 'logits_unbiased',
            'fid': '2048',
            'kid': '2048',
            'prc': '2048',
        }[metric]

    @staticmethod
    def can_be_compiled():
        return True

    @staticmethod
    def get_dummy_input_for_compile():
        return (torch.rand([1, 3, 4, 4]) * 255).to(torch.uint8)


def get_inception_model(inception_weights_path: str = ""):
    model = FeatureExtractorInceptionV3(
        "inception_model",
        ["2048", "logits_unbiased"],
        inception_weights_path=inception_weights_path,
    )
    return model


def get_covariance(sigma: torch.Tensor, total: torch.Tensor, num_examples: int) -> torch.Tensor:
    """Computes covariance of the input tensor."""
    if num_examples == 0:
        return torch.zeros_like(sigma)

    sub_matrix = torch.outer(total, total)
    sub_matrix = sub_matrix / num_examples
    return (sigma - sub_matrix) / (num_examples - 1)


class TextCondBertEvaluator:
    def __init__(
        self,
        device,
        enable_fid: bool = True,
        stat_path: str = "",
        inception_weights_path: str = "",
        use_dummy_fid_stat: bool = False,
    ):
        self._device = device
        self._enable_fid = enable_fid

        self._fid_num_features = 2048
        self._is_eps = 1e-16
        self._fid_eps = 1e-6

        # Only build inception + load stats if FID enabled
        if self._enable_fid:
            self._inception_model = get_inception_model(inception_weights_path).to(self._device)
            self._inception_model.eval()

            if stat_path:
                if not os.path.isfile(stat_path):
                    raise FileNotFoundError(f"FID stat_path not found: {stat_path}")
                fid_stat = _safe_torch_load(stat_path)
                self.mu_real = fid_stat['mu'].to(torch.float64)
                self.sigma_real = fid_stat['sigma'].to(torch.float64)
            else:
                if not use_dummy_fid_stat:
                    raise ValueError(
                        "enable_fid=True but stat_path is empty and use_dummy_fid_stat=False. "
                        "For toy pipeline set use_dummy_fid_stat=True, "
                        "for real eval set stat_path to a real dataset stat."
                    )
                # Dummy "real" distribution: mu=0, sigma=I (FID is NOT meaningful; only for pipeline check)
                self.mu_real = torch.zeros(self._fid_num_features, dtype=torch.float64)
                self.sigma_real = torch.eye(self._fid_num_features, dtype=torch.float64)

        self.reset_metrics()

    def reset_metrics(self):
        self._num_examples = 0
        self._num_updates = 0

        if self._enable_fid:
            self._fid_fake_sigma = torch.zeros(
                (self._fid_num_features, self._fid_num_features),
                dtype=torch.float64, device=self._device
            )
            self._fid_fake_total = torch.zeros(
                self._fid_num_features, dtype=torch.float64, device=self._device
            )

    def update(
        self,
        fake_images: torch.Tensor,
        text_conditions: List[str],
        codebook_indices: Optional[torch.Tensor] = None
    ):
        if not self._enable_fid:
            return

        batch_size = fake_images.shape[0]
        self._num_examples += batch_size
        self._num_updates += 1

        unscaled_image = (fake_images * 255).to(torch.uint8)

        features_fake = self._inception_model(unscaled_image)
        # features_fake['2048'] is [B, 2048]
        feats = features_fake['2048'].to(torch.float64)
        for f_fake in feats:
            self._fid_fake_total += f_fake
            self._fid_fake_sigma += torch.outer(f_fake, f_fake)

        del features_fake, feats, unscaled_image
        gc.collect()

    def result(self) -> Mapping[Text, torch.Tensor]:
        eval_score = {}

        if not self._enable_fid:
            return eval_score

        if self._num_examples < 1:
            raise ValueError("No examples to evaluate.")

        print("Compute FID")
        mu_real = self.mu_real
        mu_fake = self._fid_fake_total / self._num_examples
        sigma_real = self.sigma_real
        sigma_fake = get_covariance(self._fid_fake_sigma, self._fid_fake_total, self._num_examples)

        mu_real, mu_fake = mu_real.cpu(), mu_fake.cpu()
        sigma_real, sigma_fake = sigma_real.cpu(), sigma_fake.cpu()

        diff = mu_real - mu_fake

        # Product might be almost singular. Force double to avoid dtype mismatch.
        sigma_real = sigma_real.double()
        sigma_fake = sigma_fake.double()

        covmean, _ = linalg.sqrtm(sigma_real.mm(sigma_fake).numpy(), disp=False)

        if np.iscomplexobj(covmean):
            if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
                m = np.max(np.abs(covmean.imag))
                raise ValueError(f"Imaginary component {m}")
            covmean = covmean.real

        tr_covmean = np.trace(covmean)

        if not np.isfinite(covmean).all():
            tr_covmean = np.sum(np.sqrt((
                (np.diag(sigma_real) * self._fid_eps) * (np.diag(sigma_fake) * self._fid_eps)
            ) / (self._fid_eps * self._fid_eps)))

        gfid = float(
            diff.dot(diff).item()
            + torch.trace(sigma_real).item()
            + torch.trace(sigma_fake).item()
            - 2.0 * float(tr_covmean)
        )

        eval_score["FID"] = gfid
        return eval_score
