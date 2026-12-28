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
"""Rewrite 3x3 Conv2D to the Winograd algorithm."""

import numpy as np

import tvm_tirx
from tvm import relax, te
from tvm.topi.nn.winograd_util import winograd_transform_arrays
from tvm_tirx.ir.module import IRModule
from tvm_tirx.tirx import if_then_else

from ..expr_functor import PyExprMutator, mutator

# F(2x2, 3x3) computes Y = A^T [(G W G^T) * (B^T X B)] A, where X is a tile of 4x4 inputs and
# Y has 2x2 outputs.
_TILE = 2
_ALPHA = 4
_A, _B, _G = winograd_transform_arrays(_TILE, 3)

# relax::OpPatternKind::kOutEWiseFusable
_OUT_ELEMWISE_FUSABLE = 4

# The CUDA matmul schedule pads the rows to a multiple of 32 and the columns to a multiple of 64,
# so up to 32 tiles are cheaper as rows. This only affects performance.
_MAX_TILES_CHANNELS_LAST = 32


def _transform_weight(weight: np.ndarray, dtype: str, transpose: bool) -> relax.Expr:
    """Transform an OIHW weight to shape (alpha * alpha, O, I), or (alpha * alpha, I, O)."""
    out = np.einsum("ai,ocij,bj->aboc", _G, weight.astype("float64"), _G)
    out = out.reshape(_ALPHA**2, *weight.shape[:2]).astype(dtype)
    return relax.const(np.ascontiguousarray(out.transpose(0, 2, 1)) if transpose else out)


def _multiply_transposed(matrix, row, load, dtype):
    """Compute ``sum_j matrix[j][row] * load(j)`` for a symbolic row."""

    def expand(coeffs):
        terms = [
            load(j) if c == 1 else load(j) * tvm_tirx.tirx.const(float(c), dtype)
            for j, c in enumerate(coeffs)
            if c != 0
        ]
        return sum(terms[1:], terms[0])

    *rows, last = matrix.T
    result = expand(last)
    for i, coeffs in reversed(list(enumerate(rows))):
        result = if_then_else(row == i, expand(coeffs), result)
    return result


def _select_nonzeros(matrix, column, dtype):
    """Give the rows and values of the two nonzeros in a symbolic column of the matrix."""
    rows = np.array([np.flatnonzero(col) for col in matrix.T])
    values = np.take_along_axis(matrix.T, rows, axis=1)

    def select(options, dtype):
        *options, result = [tvm_tirx.tirx.const(v.item(), dtype) for v in options]
        for i, option in reversed(list(enumerate(options))):
            result = tvm_tirx.tirx.Select(column == i, option, result)
        return result

    return [select(r, "int32") for r in rows.T], [select(v, dtype) for v in values.T]


def _load_or_zero(x, b, k, row, col):
    """Give ``x[b, k, row, col]``, or zero if it is outside of the image."""
    # Clamping instead of branching makes compilation much faster.
    tirx = tvm_tirx.tirx
    h, w = [int(dim) for dim in x.shape[2:]]
    inside = tirx.And(tirx.And(row >= 0, row < h), tirx.And(col >= 0, col < w))
    row = tirx.Max(tirx.Min(row, h - 1), 0)
    col = tirx.Max(tirx.Min(col, w - 1), 0)
    return x[b, k, row, col] * tirx.Cast(x.dtype, inside)


@mutator
class _WinogradRewriter(PyExprMutator):
    def __init__(self, mod: IRModule, min_channels: int, max_image_size: int) -> None:
        super().__init__(mod)
        self.min_channels = min_channels
        self.max_image_size = max_image_size
        self.conv2d_op = tvm_tirx.ir.Op.get("relax.nn.conv2d")
        self.astype_op = tvm_tirx.ir.Op.get("relax.astype")
        # Convolutions may share a weight.
        self.transformed_weights: dict = {}

    def visit_call_(self, call: relax.Call) -> relax.Expr:
        call = super().visit_call_(call)
        if call.op != self.conv2d_op:
            return call
        weight = self._lookup(call.args[1])
        if isinstance(weight, relax.Call) and weight.op == self.astype_op:
            # ToMixedPrecision casts the weights.
            weight = self._lookup(weight.args[0])
        if (
            not isinstance(weight, tvm_tirx.ir.GenericConst)
            or not self._is_supported(call)
            or not self._is_profitable(call)
        ):
            return call
        return self._rewrite(call, weight)

    def _lookup(self, expr: relax.Expr) -> relax.Expr:
        return self.lookup_binding(expr) if isinstance(expr, relax.Var) else expr

    @staticmethod
    def _is_supported(call: relax.Call) -> bool:
        attrs = call.attrs
        data_ty, weight_ty = call.args[0].ty, call.args[1].ty
        return (
            attrs.data_layout == "NCHW"
            and attrs.kernel_layout == "OIHW"
            and attrs.out_layout in ("", "NCHW")
            and int(attrs.groups) == 1
            and all(int(s) == 1 for s in attrs.strides)
            and all(int(d) == 1 for d in attrs.dilation)
            and data_ty.dtype in ("float32", "float16")
            and data_ty.dtype == weight_ty.dtype == call.ty.dtype
            and data_ty.vdevice is None
            and weight_ty.vdevice is None
            and isinstance(data_ty.shape, relax.ShapeExpr)
            and all(isinstance(dim, tvm_tirx.ir.IntImm) for dim in data_ty.shape.values)
            and [int(dim) for dim in weight_ty.shape.values[2:]] == [3, 3]
        )

    def _is_profitable(self, call: relax.Call) -> bool:
        channels = [int(dim) for dim in call.args[1].ty.shape.values[:2]]
        image_size = [int(dim) for dim in call.args[0].ty.shape.values[2:]]
        return min(channels) >= self.min_channels and max(image_size) <= self.max_image_size

    def _rewrite(self, call: relax.Call, weight: tvm_tirx.ir.GenericConst) -> relax.Expr:
        builder = self.builder_
        n, c = [int(dim) for dim in call.args[0].ty.shape.values[:2]]
        _, o, out_h, out_w = [int(dim) for dim in call.ty.shape.values]
        pad_top, pad_left = [int(p) for p in call.attrs.padding[:2]]
        tile_h, tile_w = -(-out_h // _TILE), -(-out_w // _TILE)
        num_tiles = n * tile_h * tile_w
        # Channels first matches the memory order of the image, which matters if it is large.
        channels_first = num_tiles > _MAX_TILES_CHANNELS_LAST

        def winograd_input(x):
            def fcompute(a0, a1, *index):
                k, b, i, j = index if channels_first else (index[-1], *index[:-1])

                rows, row_coeffs = _select_nonzeros(_B, a0, x.dtype)
                cols, col_coeffs = _select_nonzeros(_B, a1, x.dtype)

                def load_row(p):
                    row = i * _TILE + p - pad_top
                    q0, q1 = [_load_or_zero(x, b, k, row, j * _TILE + q - pad_left) for q in cols]
                    return q0 * col_coeffs[0] + q1 * col_coeffs[1]

                return load_row(rows[0]) * row_coeffs[0] + load_row(rows[1]) * row_coeffs[1]

            shape = (c, n, tile_h, tile_w) if channels_first else (n, tile_h, tile_w, c)
            return te.compute((_ALPHA, _ALPHA, *shape), fcompute, name="winograd_input")

        def winograd_output(x):
            def fcompute(b, k, row, col):
                tile = (b, row // _TILE, col // _TILE)
                index = (k, *tile) if channels_first else (*tile, k)

                def load_row(p):
                    return _multiply_transposed(
                        _A, col % _TILE, lambda q: x[(p, q, *index)], x.dtype
                    )

                return _multiply_transposed(_A, row % _TILE, load_row, x.dtype)

            return te.compute((n, o, out_h, out_w), fcompute, name="winograd_output")

        dtype = str(call.ty.dtype)
        key = (weight, dtype, channels_first)
        if key not in self.transformed_weights:
            self.transformed_weights[key] = _transform_weight(
                weight.value.numpy(), dtype, transpose=not channels_first
            )
        weight = self.transformed_weights[key]
        data = builder.emit_te(winograd_input, call.args[0])
        if channels_first:
            data = builder.emit(relax.op.reshape(data, (_ALPHA**2, c, num_tiles)))
            out = builder.emit(relax.op.matmul(weight, data))
            out_shape = (_ALPHA, _ALPHA, o, n, tile_h, tile_w)
        else:
            data = builder.emit(relax.op.reshape(data, (_ALPHA**2, num_tiles, c)))
            out = builder.emit(relax.op.matmul(data, weight))
            out_shape = (_ALPHA, _ALPHA, n, tile_h, tile_w, o)
        out = builder.emit(relax.op.reshape(out, out_shape))
        # A following bias or activation can still be fused into the output transform, but not the
        # input transform of a next Winograd convolution, which blows up the expression.
        attrs = {"op_pattern": _OUT_ELEMWISE_FUSABLE}
        return builder.call_te(winograd_output, out, function_attrs=attrs)


@tvm_tirx.ir.transform.module_pass(opt_level=0, name="ConvertConv2DToWinograd")
class ConvertConv2DToWinograd:
    """Rewrite 3x3 Conv2D with constant weights to the Winograd algorithm F(2x2, 3x3).

    Winograd needs 2.25x fewer multiplications, but its transforms add memory traffic. It pays
    off unless a convolution has few channels or large images, which the thresholds exclude. The
    default thresholds were chosen on an NVIDIA GB10. Only float32 and float16 NCHW convolutions
    with static shapes, unit strides, unit dilation and one group are rewritten.

    No default pipeline runs this pass. To use it, apply it to the module before compiling, while
    weights are bound as constants and before operators are legalized.

    The transformed weights take 16/9 of the original memory. The transformed inputs can be 4x
    larger than the original ones, which float16 models need to have room for.

    Parameters
    ----------
    min_channels : int
        The minimum number of input and output channels.
    max_image_size : int
        The maximum input height and width.
    """

    def __init__(self, min_channels: int = 64, max_image_size: int = 64) -> None:
        self.min_channels = min_channels
        self.max_image_size = max_image_size

    def transform_module(self, mod: IRModule, _ctx: tvm_tirx.ir.transform.PassContext) -> IRModule:
        """IRModule-level transformation"""
        rewriter = _WinogradRewriter(mod, self.min_channels, self.max_image_size)
        for g_var, func in mod.functions_items():
            if isinstance(func, relax.Function) and not (
                func.attrs and func.attrs.get("Primitive")
            ):
                rewriter.builder_.update_func(g_var, rewriter.visit_expr(func))
        return rewriter.builder_.get()
