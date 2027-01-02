# Run the full frozen-probe suite on the untouched Bioptimus H0-mini checkpoint.
# Defaults to the canonical MedARC snapshot; pass checkpoint_path=/path off-cluster.
# Validated at Hugging Face revision 5b5cc0505d19ae558270045eb0df8c34df4d9609.

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

import torch
import torch.nn as nn
from safetensors.torch import load_file

from baselines.dinov2_small_baseline import run_frozen_baseline

H0_MINI_MEAN = [0.707223, 0.578729, 0.703617]
H0_MINI_STD = [0.211883, 0.230117, 0.177517]
H0_MINI_TRANSFORM_POLICY = "bicubic224_crop224"  # resize to 224, then center crop


class H0MiniModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        tokens = self.backbone(x)
        return {
            "cls": tokens[:, 0],
            "patches": tokens[:, self.backbone.num_prefix_tokens :],
        }

    def encode_image(self, x):
        return self.forward(x)["patches"]

    def probe_features(self, x):
        # Match H0-mini's official THUNDER frozen representation.
        out = self.forward(x)
        return torch.cat([out["cls"], out["patches"].mean(1)], dim=-1)


def load_probe_model(checkpoint_path, device):
    import timm
    from timm.layers import SwiGLUPacked

    model = timm.create_model(
        "vit_base_patch14_reg4_dinov2", pretrained=False, mlp_layer=SwiGLUPacked,
        act_layer=nn.SiLU, img_size=224, init_values=1e-5, num_classes=0,
        reg_tokens=4, mlp_ratio=5.33334, global_pool="", dynamic_img_size=True,
    )
    model.load_state_dict(load_file(str(Path(checkpoint_path) / "model.safetensors")), strict=True)
    return H0MiniModel(model).to(device).eval()


if __name__ == "__main__":
    run_frozen_baseline(
        __file__, "baseline-h0-mini", "h0-mini-vitb14-reg-distilled-untouched",
        "h0mini_vitb14_reg", "/data/H0-mini", "/data/$USER/nanopath/baselines/h0-mini",
        85_739_520, H0_MINI_TRANSFORM_POLICY, H0_MINI_MEAN, H0_MINI_STD,
    )
