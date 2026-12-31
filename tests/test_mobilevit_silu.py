"""MobileViT v1, v2 and v3 must give finite gradients whatever the input of their activation, on CPU as on GPU.

In Paddle 3.3.0 the CPU gradient of silu is x * exp(-x) / (1 + exp(-x)) ** 2 computed term by term: exp(-x) overflows
in float32 and the result is -inf, then NaN, below about -88. swish, the same function, is computed from the sigmoid.

    pip install "pytest<8"
    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_mobilevit_silu.py -q
"""
import os
import sys

import numpy as np
import paddle
import paddle.nn as nn
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
paddle.set_device("cpu")

from ppcls.arch.backbone.model_zoo import mobilevit, mobilevit_v2, mobilevit_v3

MODELS = [(m, n) for m in (mobilevit, mobilevit_v2, mobilevit_v3)
          for n in m.MODEL_URLS]


def test_the_sixteen_models_are_covered():
    assert len(MODELS) == 16


@pytest.mark.parametrize("module,name", MODELS, ids=[n for _, n in MODELS])
def test_gradients_stay_finite_when_an_activation_input_is_very_negative(
        module, name):
    paddle.seed(0)
    model = getattr(module, name)(class_num=10)
    model.train()
    # one channel of every activated convolution is pushed to about -100
    pushed = 0
    for layer in model.sublayers():
        if isinstance(layer, nn.BatchNorm2D):
            bias = layer.bias.numpy()
            bias[0] = -100.
            layer.bias.set_value(bias)
            pushed += 1
    assert pushed
    x = paddle.to_tensor(
        np.random.RandomState(0).normal(size=(2, 3, 64, 64)).astype("float32"))
    out = model(x)
    assert np.isfinite(out.numpy()).all()
    out.sum().backward()
    bad = [
        k for k, p in model.named_parameters()
        if p.grad is not None and not np.isfinite(p.grad.numpy()).all()
    ]
    assert not bad, f"{len(bad)} parameters with a NaN or infinite gradient"


@pytest.mark.parametrize("value", [-1000., -100., -88., -50., -1., 0., 1., 88., 1000.])
def test_the_activation_is_silu(value):
    """Same function as before: x * sigmoid(x), and its derivative."""
    acts = [
        l for l in mobilevit_v3.MobileViTV3_XXS().sublayers()
        if type(l).__name__ in ("Swish", "Silu")
    ]
    x = paddle.to_tensor([value], stop_gradient=False)
    y = acts[0](x)
    y.backward()
    s = float(np.exp(-np.logaddexp(0., -value)))
    np.testing.assert_allclose(float(y), value * s, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        float(x.grad), s * (1 + value * (1 - s)), rtol=1e-6, atol=1e-6)
