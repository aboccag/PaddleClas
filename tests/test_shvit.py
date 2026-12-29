"""SHViT, ported from upstream develop (8421b3f6).

    pip install "pytest<8"
    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_shvit.py -q
"""
import os
import sys

import numpy as np
import paddle
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
paddle.set_device("cpu")

from ppcls.arch import build_model
from ppcls.utils import config as cfg_utils
from ppcls.utils import logger

logger.init_logger()

# published sizes, millions of parameters (timm results-imagenet.csv)
SIZES = {"SHViT_S1": 6.33, "SHViT_S2": 11.48, "SHViT_S3": 14.25, "SHViT_S4": 16.59}


def shipped(name):
    return cfg_utils.get_config(
        os.path.join(ROOT, "ppcls/configs/ImageNet/SHViT", name + ".yaml"))


@pytest.mark.parametrize("name", SIZES)
def test_the_config_builds_the_published_network(name):
    cfg = shipped(name)
    model = build_model(cfg)
    weights = sum(int(np.prod(p.shape)) for p in model.parameters()
                  if not p.stop_gradient)
    assert weights / 1e6 == pytest.approx(SIZES[name], abs=0.02)


@pytest.mark.parametrize("name", SIZES)
def test_the_class_count_and_the_input_size_of_the_config_are_followed(name):
    cfg = shipped(name)
    cfg["Arch"]["class_num"] = 7
    model = build_model(cfg)
    model.eval()
    shape = cfg["Global"]["image_shape"]
    assert model(paddle.rand([2] + shape)).shape == [2, 7]
    crop, = [t["CropImage"]["size"] for t in cfg["Infer"]["transforms"]
             if "CropImage" in t]
    assert [3, crop, crop] == shape


@pytest.mark.parametrize("name", SIZES)
def test_no_averaged_weights(name):
    """PaddleClas exports the averaged weights when a config has an EMA block. At
    decay 0.9999 they hardly move in a short training: SHViT_S1 read 0.10 on ten
    flowers with the block, 0.94 without it."""
    assert "EMA" not in shipped(name)


def test_every_layer_receives_a_gradient():
    cfg = shipped("SHViT_S1")
    cfg["Arch"]["class_num"] = 3
    model = build_model(cfg)
    model.train()
    # the blocks start at zero (bn_weight_init=0): one step opens them
    opt = paddle.optimizer.SGD(0.1, parameters=model.parameters())
    x, y = paddle.rand([4, 3, 224, 224]), paddle.to_tensor([0, 1, 2, 0])
    for _ in range(3):
        opt.clear_grad()
        paddle.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    dead = [n for n, p in model.named_parameters()
            if not p.stop_gradient and (p.grad is None or
                                        not float(p.grad.abs().sum()) > 0)]
    assert dead == []
