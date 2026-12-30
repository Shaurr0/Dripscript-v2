"""CPU inference for the pinned OpenCLIP ViT-B-32 visual tower only."""
import torch
from torch.nn import functional as F
from torchvision import transforms as T
from safetensors import safe_open

SHA256 = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"


def preprocess(image):
    image = T.functional.resize(image, 224, T.InterpolationMode.BICUBIC)
    image = T.functional.center_crop(image, 224)
    return T.functional.normalize(
        T.functional.to_tensor(image.convert("RGB")),
        (0.48145466, 0.4578275, 0.40821073),
        (0.26862954, 0.26130258, 0.27577711))


class Encoder:
    """Use native FP32 weights without initializing a random model or a tokenizer."""
    def __init__(self, path):
        with safe_open(path, framework="pt", backend="pread") as store:
            self.weights = {k.removeprefix("visual."): store.get_tensor(k)
                            for k in store.keys() if k.startswith("visual.")}

    @torch.inference_mode()
    def encode_image(self, image, normalize=False):
        w = self.weights
        batch = image.shape[0]

        def norm(x, key):
            return F.layer_norm(x, (768,), w[key+".weight"], w[key+".bias"])

        def linear(x, key):
            return F.linear(x, w[key+".weight"], w[key+".bias"])

        patches = F.conv2d(image, w["conv1.weight"], stride=32).flatten(2).transpose(1, 2)
        tokens = torch.cat((w["class_embedding"].expand(batch, 1, -1), patches), dim=1)
        x = norm(tokens + w["positional_embedding"], "ln_pre")
        for i in range(12):
            block = f"transformer.resblocks.{i}."
            y = norm(x, block+"ln_1")
            # Match the three separate projections of OpenCLIP 4.3.0.
            weights = w[block+"attn.in_proj_weight"].chunk(3)
            biases = w[block+"attn.in_proj_bias"].chunk(3)
            q, k, v = (F.linear(y, a, b).reshape(batch, -1, 12, 64).transpose(1, 2)
                       for a, b in zip(weights, biases))
            attention = F.scaled_dot_product_attention(q, k, v, scale=0.125)
            x = x + linear(attention.transpose(1, 2).reshape_as(x), block+"attn.out_proj")
            hidden = linear(norm(x, block+"ln_2"), block+"mlp.c_fc")
            x = x + linear(F.gelu(hidden), block+"mlp.c_proj")
        features = norm(x, "ln_post")[:, 0] @ w["proj"]
        return F.normalize(features, dim=-1) if normalize else features
