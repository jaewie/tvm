# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
import shutil

import numpy as np
import pytest

import tvm
import tvm_tirx
import tvm_tirx.testing
from tvm import relax
from tvm.relax.transform import ConvertConv2DToWinograd
from tvm_tirx.runtime import load_module
from tvm_tirx.target import Target
from tvm_tirx.testing import env

requires_cxx = pytest.mark.skipif(shutil.which("g++") is None, reason="need a C++ compiler")


def _conv2d_module(
    data_shape,
    weight_shape,
    const_weight=True,
    relu=False,
    dtype="float32",
    weight_dtype=None,
    **attrs,
):
    rng = np.random.default_rng(0)
    weight = rng.standard_normal(weight_shape).astype(weight_dtype or dtype).astype(dtype)
    x = relax.Var("x", relax.TensorType(data_shape, dtype))
    w = relax.const(weight)
    if not const_weight:
        w = relax.Var("w", relax.TensorType(weight_shape, dtype))
    builder = relax.BlockBuilder()
    with builder.function("main", [x] if const_weight else [x, w]):
        with builder.dataflow():
            data = builder.emit(relax.op.nn.relu(x)) if relu else x
            out = builder.emit_output(builder.emit(relax.op.nn.conv2d(data, w, **attrs)))
        builder.emit_func_output(out)
    return builder.get(), rng.standard_normal(data_shape).astype(dtype)


def _count_conv2d(mod):
    conv2d_op = tvm_tirx.ir.Op.get("relax.nn.conv2d")
    count = 0

    def visit(expr):
        nonlocal count
        if isinstance(expr, relax.Call) and expr.op == conv2d_op:
            count += 1

    relax.analysis.post_order_visit(mod["main"], visit)
    return count


def _run(mod, data, target, device, path):
    host = {"kind": "c"}
    target = Target(host if target == "c" else {"kind": target, "host": host})
    # The C host code only uses `half` as a pointer type.
    options = ["-shared", "-fPIC", "-O2", "-Dhalf=uint16_t"]
    tvm.compile(mod, target=target).export_library(str(path), options=options)
    vm = relax.VirtualMachine(load_module(str(path)), device)
    return vm["main"](tvm_tirx.runtime.tensor(data, device)).numpy()


@requires_cxx
@pytest.mark.parametrize(
    "target",
    ["c", pytest.param("cuda", marks=pytest.mark.skipif(not env.has_cuda(), reason="need cuda"))],
)
@pytest.mark.parametrize(
    "data_shape,padding,relu",
    [
        # More than 32 tiles use the channels first layout, and the others channels last.
        ((1, 8, 14, 14), (1, 1), False),
        ((1, 8, 14, 14), (1, 1), True),
        ((2, 8, 7, 10), (0, 0), False),
        ((2, 8, 7, 10), (0, 1, 2, 3), False),
    ],
)
def test_numerical_equivalence(target, data_shape, padding, relu, tmp_path):
    mod, data = _conv2d_module(data_shape, (12, 8, 3, 3), relu=relu, padding=padding)
    after = ConvertConv2DToWinograd(min_channels=1)(mod)
    relax.analysis.check_well_formed(after)
    assert _count_conv2d(after) == 0

    device = tvm_tirx.cpu() if target == "c" else tvm_tirx.cuda()
    expected = _run(mod, data, target, device, tmp_path / "conv.so")
    actual = _run(after, data, target, device, tmp_path / "winograd.so")
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


@requires_cxx
@pytest.mark.skipif(not env.has_cuda(), reason="need cuda")
@pytest.mark.parametrize("size", [7, 14])
def test_float16(size, tmp_path):
    shape, weight_shape = (1, 32, size, size), (32, 32, 3, 3)
    mod, data = _conv2d_module(shape, weight_shape, dtype="float16", padding=(1, 1))
    after = ConvertConv2DToWinograd(min_channels=1)(mod)
    relax.analysis.check_well_formed(after)
    assert _count_conv2d(after) == 0

    reference, _ = _conv2d_module(shape, weight_shape, padding=(1, 1), weight_dtype="float16")
    device = tvm_tirx.cuda()
    expected = _run(reference, data.astype("float32"), "cuda", device, tmp_path / "conv.so")
    actual = _run(after, data, "cuda", device, tmp_path / "winograd.so")
    assert actual.dtype == "float16"
    assert np.abs(actual - expected).max() < 5e-3 * np.abs(expected).max()


def _two_conv2d_module():
    """Two consecutive convolutions that share a weight."""
    weight = relax.const(np.ones((8, 8, 3, 3), "float32"))
    x = relax.Var("x", relax.TensorType((1, 8, 14, 14), "float32"))
    builder = relax.BlockBuilder()
    with builder.function("main", [x]):
        with builder.dataflow():
            out = x
            for _ in range(2):
                out = builder.emit(relax.op.nn.conv2d(out, weight, padding=(1, 1)))
                out = builder.emit(relax.op.nn.relu(out))
            out = builder.emit_output(out)
        builder.emit_func_output(out)
    return builder.get()


def test_shared_weight():
    after = ConvertConv2DToWinograd(min_channels=1)(_two_conv2d_module())
    weights = []

    def visit(expr):
        if isinstance(expr, relax.Call) and expr.op == tvm_tirx.ir.Op.get("relax.matmul"):
            weights.append(expr.args[0])

    relax.analysis.post_order_visit(after["main"], visit)
    assert len(weights) == 2
    assert weights[0].same_as(weights[1])


def test_consecutive_conv2d_not_fused():
    """Fusing an output transform into the next input transform blows up the expression."""
    mod = tvm_tirx.ir.transform.Sequential(
        [
            ConvertConv2DToWinograd(min_channels=1),
            relax.transform.LegalizeOps(),
            relax.transform.AnnotateTIROpPattern(),
            relax.transform.FuseOps(),
            relax.transform.FuseTIR(),
        ]
    )(_two_conv2d_module())
    names = [gvar.name_hint for gvar in mod.get_global_vars()]
    assert any("winograd_output_relu" in name for name in names)
    assert not any("winograd_output" in name and "winograd_input" in name for name in names)


def test_default_thresholds():
    for channels, size, num_conv2d in [(64, 64, 0), (32, 64, 1), (64, 128, 1)]:
        mod, _ = _conv2d_module(
            (1, channels, size, size), (channels, channels, 3, 3), padding=(1, 1)
        )
        assert _count_conv2d(ConvertConv2DToWinograd()(mod)) == num_conv2d


@pytest.mark.parametrize(
    "weight_shape,kwargs",
    [
        ((8, 8, 1, 1), {}),
        ((8, 8, 5, 5), {}),
        ((8, 8, 3, 3), {"strides": (2, 2)}),
        ((8, 8, 3, 3), {"dilation": (2, 2)}),
        ((8, 4, 3, 3), {"groups": 2}),
        ((8, 8, 3, 3), {"const_weight": False}),
    ],
)
def test_unsupported_conv2d_unchanged(weight_shape, kwargs):
    mod, _ = _conv2d_module((1, 8, 14, 14), weight_shape, **kwargs)
    assert _count_conv2d(ConvertConv2DToWinograd(min_channels=1)(mod)) == 1


def test_mixed_precision():
    mod, _ = _conv2d_module((1, 8, 14, 14), (8, 8, 3, 3), padding=(1, 1))
    mod = relax.transform.ToMixedPrecision("float16")(mod)
    after = ConvertConv2DToWinograd(min_channels=1)(mod)
    relax.analysis.check_well_formed(after)
    assert _count_conv2d(mod) == 1
    assert _count_conv2d(after) == 0


def test_skip_primitive_function():
    mod, _ = _conv2d_module((1, 8, 14, 14), (8, 8, 3, 3), padding=(1, 1))
    main = mod["main"].with_attr("Primitive", True)
    mod = tvm_tirx.IRModule({"main": main})
    assert _count_conv2d(ConvertConv2DToWinograd(min_channels=1)(mod)) == 1


@pytest.mark.parametrize("target", ["cuda", "vulkan"])
@pytest.mark.parametrize("opt_in", [False, True])
def test_default_pipeline(target, opt_in):
    """The default pipelines do not run the pass, but it can be applied before them."""
    mod, _ = _conv2d_module((1, 64, 14, 14), (64, 64, 3, 3), padding=(1, 1))
    if opt_in:
        mod = ConvertConv2DToWinograd()(mod)
    mod = tvm_tirx.ir.transform.Sequential(relax.pipeline.legalize_passes(Target(target)))(mod)
    names = [gvar.name_hint for gvar in mod.get_global_vars()]
    assert any("winograd" in name for name in names) == opt_in


if __name__ == "__main__":
    tvm_tirx.testing.main()
