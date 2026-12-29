"""Regression tests for the models that could not be exported to ONNX.

    pip install "pytest<8"    (8 and later import the repository root as a package, which fails)
    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_onnx_export_fixes.py -q
"""
import os
import sys

import numpy as np
import paddle
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
paddle.set_device("cpu")

from ppcls.arch.backbone.base.dbb.dbb_block import DiverseBranchBlock, IdentityBasedConv1x1
from ppcls.arch.backbone.model_zoo import swin_transformer_v2 as swin
from ppcls.data import create_operators, preprocess
from ppcls.engine.engine import Engine
from ppcls.utils import config as cfg_utils
from ppcls.utils import logger, save_load

logger.init_logger()


def tiny_swin(window_size=4, img_size=64):
    return swin.SwinTransformerV2(
        img_size=img_size,
        class_num=7,
        embed_dim=12,
        depths=[2, 2],
        num_heads=[2, 4],
        window_size=window_size)


def expected_mask(size, window, shift):
    """Who may attend to whom in a shifted window, from geometry alone.

    After the roll, the token at i comes from (i + shift) % size. Two tokens of
    one window are neighbours in the image exactly when the roll kept their
    distance on both axes; otherwise the wrap brought them together.
    """
    origin = (np.arange(size) + shift) % size
    out = []
    for top in range(0, size, window):
        for left in range(0, size, window):
            rc = [(r, c)
                  for r in range(top, top + window)
                  for c in range(left, left + window)]
            out.append([[
                0. if origin[a[0]] - origin[b[0]] == a[0] - b[0] and
                origin[a[1]] - origin[b[1]] == a[1] - b[1] else -100.
                for b in rc
            ] for a in rc])
    return np.array(out, dtype="float32")


@pytest.mark.parametrize("size,window", [(16, 4), (16, 8), (24, 8), (12, 6)])
def test_swin_v2_shifted_window_mask(size, window):
    block = swin.SwinTransformerBlock(
        8, (size, size), 2, window_size=window, shift_size=window // 2)
    np.testing.assert_array_equal(block.attn_mask.numpy(),
                                  expected_mask(size, window, window // 2))


def test_swin_v2_unshifted_blocks_have_no_mask():
    # shift 0, and a window that covers the whole feature map
    for size, window, shift in ((16, 4, 0), (8, 8, 4)):
        block = swin.SwinTransformerBlock(
            8, (size, size), 2, window_size=window, shift_size=shift)
        assert block.shift_size == 0 and block.attn_mask is None


def test_swin_v2_mask_is_used():
    """A token must not see another across the wrap: perturbing the far corner
    of the image leaves the attention output of the near corner unchanged."""
    paddle.seed(0)
    block = swin.SwinTransformerBlock(8, (16, 16), 2, window_size=4, shift_size=2)
    block.eval()
    x = paddle.randn([1, 256, 8])
    y = x.clone()
    y[0, 255] = y[0, 255] + 5.
    delta = (block(x) - block(y)).abs().max(-1).numpy().reshape(16, 16)
    # (15, 15) shares its shifted window with (14..15, 14..15) only; the wrap
    # also puts (0..1, 0..1) and the two other corners in it.
    assert delta[14:, 14:].min() > 1e-3
    delta[14:, 14:] = 0
    assert delta.max() < 1e-6


def test_swin_v2_static_graph_equals_dygraph(tmp_path):
    paddle.seed(0)
    net = tiny_swin()
    net.eval()
    x = paddle.randn([2, 3, 64, 64])
    want = net(x).numpy()
    static = paddle.jit.to_static(
        net,
        input_spec=[paddle.static.InputSpec([None, 3, 64, 64], "float32")],
        full_graph=True)
    paddle.jit.save(static, str(tmp_path / "m"))
    got = paddle.jit.load(str(tmp_path / "m"))(x).numpy()
    assert want.shape == (2, 7)
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_swin_v2_loads_a_checkpoint_by_path(tmp_path):
    net, other = tiny_swin(), tiny_swin()
    paddle.save(net.state_dict(), str(tmp_path / "w.pdparams"))
    swin._load_pretrained(str(tmp_path / "w"), other, "")
    np.testing.assert_array_equal(net.head.weight.numpy(),
                                  other.head.weight.numpy())


@pytest.mark.parametrize("url,flags,want", [
    ("https://h/A_22kto1k_pretrained.pdparams",
     dict(use_imagenet22kto1k_pretrained=True),
     "https://h/A_22kto1k_pretrained.pdparams"),
    ("https://h/A_22kto1k_pretrained.pdparams",
     dict(use_imagenet22k_pretrained=True),
     "https://h/A_22k_pretrained.pdparams"),
    ("https://h/A_22kto1k_pretrained.pdparams", {},
     "https://h/A_22kto1k_pretrained.pdparams"),
    ("https://h/A_pretrained.pdparams",
     dict(use_imagenet22kto1k_pretrained=True),
     "https://h/A_22kto1k_pretrained.pdparams"),
])
def test_imagenet22k_suffix_is_written_once(monkeypatch, tmp_path, url, flags,
                                            want):
    asked = []
    net = paddle.nn.Linear(1, 1)
    paddle.save(net.state_dict(), str(tmp_path / "w.pdparams"))

    def fake(u):
        asked.append(u)
        return str(tmp_path / "w.pdparams")

    monkeypatch.setattr(save_load, "get_weights_path_from_url", fake)
    save_load.load_dygraph_pretrain(net, url, **flags)
    assert asked == [want]


# groups == channels is left out: that block averages with nn.AvgPool2D(padding=1),
# which excludes the padding from the divisor, and no kernel can say that on the
# border pixels. No config of the repository builds a depthwise DBB.
@pytest.mark.parametrize("cin,cout,stride,groups", [
    (8, 8, 1, 1), (8, 16, 2, 1), (8, 8, 1, 4)
])
def test_dbb_reparameterized_equals_training_time_block(cin, cout, stride,
                                                        groups):
    paddle.seed(0)
    block = DiverseBranchBlock(cin, cout, 3, stride=stride, groups=groups)
    block.train()
    for _ in range(3):  # running statistics that are not the initial ones
        block(paddle.randn([4, cin, 16, 16]) * 2 + 1)
    block.eval()
    x = paddle.randn([2, cin, 17, 17])
    want = block(x).numpy()
    block.re_parameterize()
    assert block.dbb_reparam.weight.dtype == paddle.float32
    np.testing.assert_allclose(block(x).numpy(), want, atol=1e-5)


def test_dbb_identity_kernel_is_float32():
    conv = IdentityBasedConv1x1(4)
    assert conv.get_actual_kernel().dtype == paddle.float32
    x = paddle.randn([1, 4, 3, 3])
    np.testing.assert_array_equal(conv(x).numpy(), x.numpy())


@pytest.mark.parametrize("metric,act", [
    ({"Train": [{"TopkAcc": {"topk": [1, 5]}}]}, "Softmax"),
    (None, "Softmax"),
    ({"Eval": [{"TopkAcc": {"topk": [1, 5]}}]}, "Softmax"),
    ({"Eval": [{"ATTRMetric": None}]}, "Sigmoid"),
])
def test_export_without_an_eval_metric(tmp_path, metric, act):
    """adaface_ir18 has Metric.Train only: its evaluation has its own metric."""
    root = os.path.join(os.path.dirname(__file__), "..")
    cfg = cfg_utils.get_config(
        os.path.join(root, "ppcls/configs/ImageNet/PPLCNet/PPLCNet_x0_25.yaml"),
        overrides=[
            "Global.device=cpu", "Global.export_with_pir=True",
            f"Global.output_dir={tmp_path}",
            f"Global.save_inference_dir={tmp_path}/inf"
        ],
        show=False)
    if metric is None:
        del cfg["Metric"]
    else:
        cfg["Metric"] = metric
    Engine(cfg, mode="export").export()
    graph = [
        open(tmp_path / "inf" / n).read() for n in os.listdir(tmp_path / "inf")
        if n.endswith(".json")
    ][0].lower()
    assert ("softmax" in graph) == (act == "Softmax")


def configs():
    root = os.path.join(os.path.dirname(__file__), "..", "ppcls", "configs")
    return sorted(
        os.path.join(d, f)
        for d, _, fs in os.walk(root) for f in fs if f.endswith(".yaml"))


def operator_names(node):
    """Every operator a config names, whatever dataset it sits in."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("transform_ops", "transforms",
                       "batch_transform_ops") and isinstance(value, list):
                for op in value:
                    if isinstance(op, dict):
                        yield from op
            yield from operator_names(value)
    elif isinstance(node, list):
        for value in node:
            yield from operator_names(value)


# configs that name an operator no file of this repository defines
UNDEFINED = {
    "ResNet50_UReID_infer.yaml": {"RandomCrop"},
    "FixMatchCCSSL_cifar10_4000_4gpu.yaml": {"RawColorJitter"},
    "FixMatchCCSSL_cifar100_10000_4gpu.yaml": {"RawColorJitter"},
}


def test_every_operator_a_config_names_can_be_built():
    """BlurImage was defined and not imported: clarity_assessment could not train."""
    missing = {}
    for path in configs():
        with open(path) as f:
            names = set(operator_names(yaml.safe_load(f)))
        absent = {n for n in names if not hasattr(preprocess, n)}
        if absent:
            missing[os.path.basename(path)] = absent
    assert missing == UNDEFINED


def test_blur_image_labels_its_own_images():
    op, = create_operators([{"BlurImage": {"ratio": 1.0}}])
    image = np.random.RandomState(0).randint(0, 255, (32, 32, 3), "uint8")
    out = op({"img": image})
    assert out["blur_image"] == 1 and (out["img"] != image).any()


@pytest.mark.parametrize("config,channels", [
    ("ImageNet/ResNet/ResNet50_amp_O1_ultra.yaml", 4),
    ("ImageNet/ResNet/ResNet50_amp_O2_ultra.yaml", 4),
    ("ImageNet/SENet/SE_ResNeXt101_32x4d_amp_O2_ultra.yaml", 4),
    ("ImageNet/ResNet/ResNet50.yaml", 3),
])
def test_exported_description_keeps_the_channel_count(tmp_path, config,
                                                      channels):
    """Four channels in, "channel_num: 3" out: a reader fed one plane too few."""
    root = os.path.join(os.path.dirname(__file__), "..")
    labels = tmp_path / "labels.txt"
    labels.write_text("0 a\n1 b\n")
    cfg = cfg_utils.get_config(
        os.path.join(root, "ppcls/configs", config),
        overrides=[f"Infer.PostProcess.class_id_map_file={labels}"])
    cfg_utils.dump_infer_config(cfg,
                                str(tmp_path / "i.yml"),
                                cfg["Global"]["image_shape"])
    dumped = yaml.safe_load((tmp_path / "i.yml").read_text())
    norm, = [
        op["NormalizeImage"] for op in dumped["PreProcess"]["transform_ops"]
        if "NormalizeImage" in op
    ]
    assert norm["channel_num"] == channels == cfg["Global"]["image_shape"][0]


def dumped_scale(tmp_path, cfg):
    labels = tmp_path / "labels.txt"
    labels.write_text("0 a\n1 b\n")
    if cfg.get("Infer"):
        cfg["Infer"]["PostProcess"]["class_id_map_file"] = str(labels)
    cfg_utils.dump_infer_config(cfg, str(tmp_path / "i.yml"), [3, 224, 224])
    ops = yaml.safe_load(
        (tmp_path / "i.yml").read_text())["PreProcess"]["transform_ops"]
    norm, = [op["NormalizeImage"] for op in ops if "NormalizeImage" in op]
    return norm["scale"]


def infer_normalize(cfg):
    norm, = [
        op["NormalizeImage"] for op in cfg["Infer"]["transforms"]
        if "NormalizeImage" in op
    ]
    return norm


@pytest.mark.parametrize("config,expected", [
    ("ImageNet/ResNet/ResNet50.yaml", 1.0 / 255.0),
    ("ImageNet/RedNet/RedNet26.yaml", 1.0),
    ("ImageNet/EfficientNetV2/EfficientNetV2_S.yaml", 1.0),
    ("Vehicle/ResNet50_ReID.yaml", 0.00392157),
])
def test_exported_scale_of_a_shipped_config(tmp_path, config, expected):
    """A number has no split(): the training ended, then the export crashed."""
    cfg = cfg_utils.get_config(
        os.path.join(os.path.dirname(__file__), "../ppcls/configs", config))
    assert dumped_scale(tmp_path, cfg) == expected


@pytest.mark.parametrize("written", [
    "1.0/255.0", "1./255.", 1.0 / 255.0, 0.00392157, "0.00392157", 1, None
])
def test_exported_scale_is_the_one_the_network_was_trained_with(tmp_path,
                                                                written):
    cfg = cfg_utils.get_config(
        os.path.join(
            os.path.dirname(__file__),
            "../ppcls/configs/ImageNet/ResNet/ResNet50.yaml"))
    norm = infer_normalize(cfg)
    norm["scale"] = written
    in_training = preprocess.NormalizeImage(**norm).scale
    assert np.float32(dumped_scale(tmp_path, cfg)) == in_training


def test_every_imagenet_recipe_ends_with_the_channel_first_step():
    """Infer.transforms is what an exported model is fed: without ToCHWImage the
    network receives 384 channels of 384x3 (EfficientNetV2_S, 2026-12-29)."""
    import glob
    import yaml
    configs = os.path.join(
        os.path.dirname(__file__), "../ppcls/configs/ImageNet")
    missing, seen = [], 0
    for path in glob.glob(os.path.join(configs, "**/*.yaml"), recursive=True):
        with open(path, encoding="utf-8") as f:
            transforms = ((yaml.safe_load(f) or {}).get("Infer") or
                          {}).get("transforms")
        if not transforms:
            continue
        seen += 1
        if not any("ToCHWImage" in t for t in transforms):
            missing.append(os.path.relpath(path, configs))
    assert seen > 250
    assert missing == []
