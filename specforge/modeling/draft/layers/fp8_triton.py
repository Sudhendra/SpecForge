"""Delayed-scale single-pass FP8 Triton linear and SwiGLU-down kernels.

All state is kept in plain Python ``DelayedFP8State`` objects (never registered
as parameters or buffers). Training saves the scaling history separately
from exported draft weights. All Triton kernels use
64-bit pointer arithmetic to support large ``M * N`` activation tensors.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
except ImportError:
    # Optional for HF exports; importing this fused-only module still requires it.
    raise

__all__ = [
    "DelayedFP8Scales",
    "DelayedFP8State",
    "delayed_fp8_linear",
    "delayed_fp8_multi_linear",
    "fused_swiglu_down_fp8",
]

_FP8_E4M3_MAX = 448.0
_MIN_SCALE_AMAX = 1e-12
_AMAX_BUCKETS = 64


class DelayedFP8State:
    """Mutable per-projection delayed-scaling state (not persisted in state_dict)."""

    def __init__(self, device: torch.device | str) -> None:
        self.sx = torch.tensor(1.0 / _FP8_E4M3_MAX, device=device, dtype=torch.float32)
        self.sw = torch.tensor(1.0 / _FP8_E4M3_MAX, device=device, dtype=torch.float32)
        self.sg = torch.tensor(1.0 / _FP8_E4M3_MAX, device=device, dtype=torch.float32)
        self.ax = torch.zeros((_AMAX_BUCKETS,), device=device, dtype=torch.float32)
        self.aw = torch.zeros((_AMAX_BUCKETS,), device=device, dtype=torch.float32)
        self.ag = torch.zeros((_AMAX_BUCKETS,), device=device, dtype=torch.float32)
        self.fwd_initialized = False
        self.bwd_initialized = False
        self.scale_epoch = 0
        self._w_cache_key: tuple[int, int, int] | None = None
        self._wq_cache: Tensor | None = None
        self._wqt_cache: Tensor | None = None

    def invalidate_weight_cache(self) -> None:
        self._w_cache_key = None
        self._wq_cache = None
        self._wqt_cache = None


@dataclass
class _SharedInputScale:
    """Shared input activation scale/amax for projections reading the same tensor."""

    sx: Tensor
    ax: Tensor
    initialized: bool = False

    @classmethod
    def create(cls, device: torch.device | str) -> _SharedInputScale:
        return cls(
            sx=torch.tensor(1.0 / _FP8_E4M3_MAX, device=device, dtype=torch.float32),
            ax=torch.zeros((_AMAX_BUCKETS,), device=device, dtype=torch.float32),
        )


@triton.jit
def _delayed_quant_t_fp8_kernel(
    x_ptr,
    y_ptr,
    yt_ptr,
    scale_in_ptr,
    next_amax_ptr,
    num_rows,
    num_cols,
    rows_pad,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    need_n: tl.constexpr,
    need_t: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    inv_s = 1.0 / tl.load(scale_in_ptr)
    rm = pid_m * block_m + tl.arange(0, block_m)
    rn = pid_n * block_n + tl.arange(0, block_n)
    mask = (rm[:, None] < num_rows) & (rn[None, :] < num_cols)
    x = tl.load(x_ptr + rm[:, None] * num_cols + rn[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    bmax = tl.max(tl.abs(x))
    slot = ((pid_m * 31 + pid_n) & 63).to(tl.int32)
    if bmax > tl.load(next_amax_ptr + slot):
        tl.atomic_max(next_amax_ptr + slot, bmax)
    q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    # Use transposed strides for the second store in both quantizers.
    # Transposing the FP8 tile and predicate can drop lanes on Hopper.
    if need_n:
        tl.store(y_ptr + rm[:, None] * num_cols + rn[None, :], q, mask=mask)
    if need_t:
        tl.store(
            yt_ptr + rm[:, None] + rn[None, :] * rows_pad,
            q,
            mask=mask,
        )


@triton.jit
def _swiglu_to_fp8_fwd_kernel(
    gate_ptr,
    up_ptr,
    y_ptr,
    yt_ptr,
    scale_in_ptr,
    next_amax_ptr,
    num_rows,
    inter_size,
    rows_pad,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    need_t: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    inv_s = 1.0 / tl.load(scale_in_ptr)
    rm = pid_m * block_m + tl.arange(0, block_m)
    rn = pid_n * block_n + tl.arange(0, block_n)
    mask = (rm[:, None] < num_rows) & (rn[None, :] < inter_size)
    g = tl.load(
        gate_ptr + rm[:, None] * inter_size + rn[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    u = tl.load(
        up_ptr + rm[:, None] * inter_size + rn[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    val = g * tl.sigmoid(g) * u
    bmax = tl.max(tl.abs(val))
    slot = ((pid_m * 31 + pid_n) & 63).to(tl.int32)
    if bmax > tl.load(next_amax_ptr + slot):
        tl.atomic_max(next_amax_ptr + slot, bmax)
    q = tl.clamp(val * inv_s, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(y_ptr + rm[:, None] * inter_size + rn[None, :], q, mask=mask)
    if need_t:
        tl.store(
            yt_ptr + rm[:, None] + rn[None, :] * rows_pad,
            q,
            mask=mask,
        )


@triton.jit
def _fused_swiglu_bwd_kernel(
    gate_ptr,
    up_ptr,
    grad_act_ptr,
    grad_gate_ptr,
    grad_up_ptr,
    inter_size,
    block_n: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * block_n + tl.arange(0, block_n)
    mask = cols < inter_size
    off = row * inter_size + cols
    g = tl.load(gate_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + off, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(grad_act_ptr + off, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    silu = g * sig
    dgate = do * u * sig * (1.0 + g * (1.0 - sig))
    dup = do * silu
    tl.store(grad_gate_ptr + off, dgate.to(grad_gate_ptr.dtype.element_ty), mask=mask)
    tl.store(grad_up_ptr + off, dup.to(grad_up_ptr.dtype.element_ty), mask=mask)


def _pad16(size: int) -> int:
    return ((size + 15) // 16) * 16


def _delayed_quant_fp8(
    x: Tensor,
    scale_buf: Tensor,
    next_amax_buf: Tensor,
    *,
    need_n: bool = True,
    need_t: bool = True,
) -> tuple[Tensor | None, Tensor | None]:
    rows, cols = x.shape
    rows_pad = _pad16(rows)
    y = (
        torch.empty((rows_pad, cols), device=x.device, dtype=torch.float8_e4m3fn)
        if need_n
        else x
    )
    yt = (
        torch.empty((cols, rows_pad), device=x.device, dtype=torch.float8_e4m3fn)
        if need_t
        else x
    )
    if rows_pad > rows:
        if need_n:
            y[rows:].zero_()
        if need_t:
            yt[:, rows:].zero_()
    _delayed_quant_t_fp8_kernel[(triton.cdiv(rows, 128), triton.cdiv(cols, 128))](
        x,
        y,
        yt,
        scale_buf,
        next_amax_buf,
        rows,
        cols,
        rows_pad,
        block_m=128,
        block_n=128,
        need_n=need_n,
        need_t=need_t,
        num_warps=8,
    )
    return (y if need_n else None), (yt if need_t else None)


def _get_or_quantize_weight(
    weight: Tensor, state: DelayedFP8State, *, need_t: bool
) -> tuple[Tensor, Tensor | None]:
    cache_key = (weight._version, weight.data_ptr(), state.scale_epoch)
    if (
        state._w_cache_key == cache_key
        and state._wq_cache is not None
        and (not need_t or state._wqt_cache is not None)
    ):
        return state._wq_cache, state._wqt_cache
    wq, wqt = _delayed_quant_fp8(weight, state.sw, state.aw, need_n=True, need_t=need_t)
    state._w_cache_key = cache_key
    state._wq_cache = wq
    state._wqt_cache = wqt
    return wq, wqt


class _DelayedFP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        state: DelayedFP8State,
        grad_enabled: bool,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]).contiguous()
        rows = x2.shape[0]
        need_dx = grad_enabled and x.requires_grad
        need_dw = grad_enabled and weight.requires_grad
        if not state.fwd_initialized:
            state.sx.copy_(
                x2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            state.sw.copy_(
                weight.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            state.fwd_initialized = True
        xq, xqt = _delayed_quant_fp8(
            x2, state.sx, state.ax, need_n=True, need_t=need_dw
        )
        wq, wqt = _get_or_quantize_weight(weight, state, need_t=need_dx)
        y2 = torch._scaled_mm(
            xq, wq.t(), scale_a=state.sx, scale_b=state.sw, out_dtype=x.dtype
        )[:rows]
        if bias is not None:
            y2 = y2 + bias
        ctx.save_for_backward(
            xqt if need_dw else None,
            wqt if need_dx else None,
        )
        ctx.state = state
        ctx.x_shape = x_shape
        ctx.w_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.has_bias = bias is not None
        return y2.view(*x_shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        xqt, wqt = ctx.saved_tensors
        state = ctx.state
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]

        gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        rows = gy2.shape[0]
        if not state.bwd_initialized:
            state.sg.copy_(
                gy2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            state.bwd_initialized = True

        dx = dw = db = None
        if need_dx or need_dw:
            gyq, gyqt = _delayed_quant_fp8(
                gy2, state.sg, state.ag, need_n=need_dx, need_t=need_dw
            )
            if need_dx:
                dx = torch._scaled_mm(
                    gyq,
                    wqt.t(),
                    scale_a=state.sg,
                    scale_b=state.sw,
                    out_dtype=grad_out.dtype,
                )[:rows].view(ctx.x_shape)
            if need_dw:
                dw = torch._scaled_mm(
                    gyqt,
                    xqt.t(),
                    scale_a=state.sg,
                    scale_b=state.sx,
                    out_dtype=ctx.w_dtype,
                )
        if need_db:
            db = gy2.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtype)
        return dx, dw, db, None, None


class _DelayedFP8MultiLinearFn(torch.autograd.Function):
    """Quantize a shared input tensor once across multiple projections (e.g. Q/K/V or gate/up)."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        shared_x: _SharedInputScale,
        states: tuple[DelayedFP8State, ...],
        grad_enabled: bool,
        *weights_and_biases: Tensor | None,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        num_proj = len(states)
        weights = [weights_and_biases[2 * i] for i in range(num_proj)]
        biases = [weights_and_biases[2 * i + 1] for i in range(num_proj)]

        x_shape = x.shape
        x2 = x.reshape(-1, x_shape[-1]).contiguous()
        rows = x2.shape[0]
        need_dx = grad_enabled and x.requires_grad
        any_need_dw = grad_enabled and any(w.requires_grad for w in weights)

        if not shared_x.initialized:
            shared_x.sx.copy_(
                x2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            shared_x.initialized = True
        xq, xqt = _delayed_quant_fp8(
            x2, shared_x.sx, shared_x.ax, need_n=True, need_t=any_need_dw
        )

        outputs = []
        saved_wqts: list[Tensor | None] = []
        for weight, bias, st in zip(weights, biases, states):
            if not st.fwd_initialized:
                st.sw.copy_(
                    weight.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
                    / _FP8_E4M3_MAX
                )
                st.fwd_initialized = True
            wq, wqt = _get_or_quantize_weight(weight, st, need_t=need_dx)
            y2 = torch._scaled_mm(
                xq, wq.t(), scale_a=shared_x.sx, scale_b=st.sw, out_dtype=x.dtype
            )[:rows]
            if bias is not None:
                y2 = y2 + bias
            outputs.append(y2.view(*x_shape[:-1], weight.shape[0]))
            saved_wqts.append(wqt if need_dx else None)

        ctx.save_for_backward(xqt if any_need_dw else None, *saved_wqts)
        ctx.shared_x = shared_x
        ctx.states = states
        ctx.x_shape = x_shape
        ctx.w_dtypes = tuple(w.dtype for w in weights)
        ctx.bias_dtypes = tuple(b.dtype if b is not None else None for b in biases)
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outs: Tensor):
        # Unpack once: activation checkpointing allows a single unpack.
        xqt, *wqts = ctx.saved_tensors
        shared_x = ctx.shared_x
        states = ctx.states
        need_dx = ctx.needs_input_grad[0]

        dx_accum = None
        param_grads: list[Tensor | None] = []
        for idx, (grad_out, wqt, st) in enumerate(zip(grad_outs, wqts, states)):
            # Weights and biases follow x, shared_x, states and grad_enabled.
            need_dw = ctx.needs_input_grad[4 + 2 * idx]
            need_db = (
                ctx.bias_dtypes[idx] is not None
                and ctx.needs_input_grad[4 + 2 * idx + 1]
            )
            gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
            rows = gy2.shape[0]
            if not st.bwd_initialized:
                st.sg.copy_(
                    gy2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
                )
                st.bwd_initialized = True
            dw = db = None
            if need_dx or need_dw:
                gyq, gyqt = _delayed_quant_fp8(
                    gy2, st.sg, st.ag, need_n=need_dx, need_t=need_dw
                )
                if need_dx:
                    dx_i = torch._scaled_mm(
                        gyq,
                        wqt.t(),
                        scale_a=st.sg,
                        scale_b=st.sw,
                        out_dtype=grad_out.dtype,
                    )[:rows].view(ctx.x_shape)
                    dx_accum = dx_i if dx_accum is None else (dx_accum + dx_i)
                if need_dw:
                    dw = torch._scaled_mm(
                        gyqt,
                        xqt.t(),
                        scale_a=st.sg,
                        scale_b=shared_x.sx,
                        out_dtype=ctx.w_dtypes[idx],
                    )
            if need_db:
                db = gy2.sum(dim=0, dtype=torch.float32).to(ctx.bias_dtypes[idx])
            param_grads.extend((dw, db))
        return (dx_accum, None, None, None, *param_grads)


class _FusedSwiGLUDownFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate: Tensor,
        up: Tensor,
        down_weight: Tensor,
        state: DelayedFP8State,
        grad_enabled: bool,
    ):
        if torch.compiler.is_compiling():
            raise ValueError("fp8_backbone does not support torch.compile")
        prefix = gate.shape[:-1]
        inter_size = gate.shape[-1]
        g2 = gate.reshape(-1, inter_size).contiguous()
        u2 = up.reshape(-1, inter_size).contiguous()
        rows = g2.shape[0]
        rows_pad = _pad16(rows)
        need_dgu = grad_enabled and (gate.requires_grad or up.requires_grad)
        need_dw = grad_enabled and down_weight.requires_grad

        if not state.fwd_initialized:
            act_max = (
                (F.silu(g2.float()) * u2.float())
                .abs()
                .amax()
                .clamp(min=_MIN_SCALE_AMAX)
            )
            state.sx.copy_(act_max / _FP8_E4M3_MAX)
            state.sw.copy_(
                down_weight.abs().amax().float().clamp(min=_MIN_SCALE_AMAX)
                / _FP8_E4M3_MAX
            )
            state.fwd_initialized = True

        xq = torch.empty(
            (rows_pad, inter_size), device=gate.device, dtype=torch.float8_e4m3fn
        )
        xqt = (
            torch.empty(
                (inter_size, rows_pad), device=gate.device, dtype=torch.float8_e4m3fn
            )
            if need_dw
            else xq
        )
        if rows_pad > rows:
            xq[rows:].zero_()
            if need_dw:
                xqt[:, rows:].zero_()
        _swiglu_to_fp8_fwd_kernel[
            (triton.cdiv(rows, 128), triton.cdiv(inter_size, 128))
        ](
            g2,
            u2,
            xq,
            xqt,
            state.sx,
            state.ax,
            rows,
            inter_size,
            rows_pad,
            block_m=128,
            block_n=128,
            need_t=need_dw,
            num_warps=8,
        )

        wq, wqt = _get_or_quantize_weight(down_weight, state, need_t=need_dgu)
        y2 = torch._scaled_mm(
            xq, wq.t(), scale_a=state.sx, scale_b=state.sw, out_dtype=gate.dtype
        )[:rows]
        ctx.save_for_backward(
            g2 if need_dgu else None,
            u2 if need_dgu else None,
            xqt if need_dw else None,
            wqt if need_dgu else None,
        )
        ctx.state = state
        ctx.prefix = prefix
        ctx.inter_size = inter_size
        ctx.w_dtype = down_weight.dtype
        return y2.view(*prefix, down_weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: Tensor):
        g2, u2, xqt, wqt = ctx.saved_tensors
        state = ctx.state
        need_dgate = ctx.needs_input_grad[0]
        need_dup = ctx.needs_input_grad[1]
        need_dgu = need_dgate or need_dup
        need_dw = ctx.needs_input_grad[2]

        gy2 = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        rows = gy2.shape[0]
        if not state.bwd_initialized:
            state.sg.copy_(
                gy2.abs().amax().float().clamp(min=_MIN_SCALE_AMAX) / _FP8_E4M3_MAX
            )
            state.bwd_initialized = True

        dgate = dup = dw = None
        if need_dgu or need_dw:
            gyq, gyqt = _delayed_quant_fp8(
                gy2, state.sg, state.ag, need_n=need_dgu, need_t=need_dw
            )
            if need_dgu:
                dact = torch._scaled_mm(
                    gyq,
                    wqt.t(),
                    scale_a=state.sg,
                    scale_b=state.sw,
                    out_dtype=grad_out.dtype,
                )[:rows]
                dg2 = torch.empty_like(g2)
                du2 = torch.empty_like(u2)
                _fused_swiglu_bwd_kernel[(rows, triton.cdiv(ctx.inter_size, 1024))](
                    g2,
                    u2,
                    dact,
                    dg2,
                    du2,
                    ctx.inter_size,
                    block_n=1024,
                    num_warps=4,
                )
                if need_dgate:
                    dgate = dg2.view(*ctx.prefix, ctx.inter_size)
                if need_dup:
                    dup = du2.view(*ctx.prefix, ctx.inter_size)
            if need_dw:
                dw = torch._scaled_mm(
                    gyqt,
                    xqt.t(),
                    scale_a=state.sg,
                    scale_b=state.sx,
                    out_dtype=ctx.w_dtype,
                )
        return dgate, dup, dw, None, None


def delayed_fp8_linear(x: Tensor, linear: nn.Linear, state: DelayedFP8State) -> Tensor:
    """Run ``linear(x)`` using single-pass delayed-scale FP8 GEMMs."""
    # Function.forward runs without grad: pass the caller's mode so eval and
    # replay forwards skip the transposed copies.
    return _DelayedFP8LinearFn.apply(
        x, linear.weight, linear.bias, state, torch.is_grad_enabled()
    )


def delayed_fp8_multi_linear(
    x: Tensor,
    linears: tuple[nn.Linear, ...],
    states: tuple[DelayedFP8State, ...],
    shared_x: _SharedInputScale,
) -> tuple[Tensor, ...]:
    """Quantize ``x`` once and apply multiple ``nn.Linear`` projections in FP8."""
    flat: list[Tensor | None] = []
    for linear in linears:
        flat.append(linear.weight)
        flat.append(linear.bias)
    return _DelayedFP8MultiLinearFn.apply(
        x, shared_x, states, torch.is_grad_enabled(), *flat
    )


def fused_swiglu_down_fp8(
    gate: Tensor,
    up: Tensor,
    down_proj: nn.Linear,
    state: DelayedFP8State,
) -> Tensor:
    """Fuse ``silu(gate) * up -> FP8`` and the bias-free ``down_proj`` GEMM."""
    return _FusedSwiGLUDownFP8Fn.apply(
        gate, up, down_proj.weight, state, torch.is_grad_enabled()
    )


class DelayedFP8Scales:
    """Projection and shared input scales, in the same order on every rank."""

    def __init__(
        self, states: list[DelayedFP8State], shared: list[_SharedInputScale]
    ) -> None:
        self.states = states
        self.shared = shared

    def _pairs(self):
        for st in self.states:
            yield st.sx, st.ax
            yield st.sw, st.aw
            yield st.sg, st.ag
        for sh in self.shared:
            yield sh.sx, sh.ax

    def maxima(self) -> Tensor:
        """Pack all local maxima for a single cross-rank reduction."""
        return torch.stack([buckets for _, buckets in self._pairs()]).amax(dim=1)

    def saturation(self, maxima: Tensor) -> Tensor:
        """Largest pooled maximum over the range its current scale covers.

        Above 1, the last step clamped values to the FP8 range. Non-finite when
        a maximum is.
        """
        scales = torch.stack([scale for scale, _ in self._pairs()])
        return (maxima / (scales * _FP8_E4M3_MAX)).amax()

    @torch.no_grad()
    def update(self, maxima: Tensor) -> None:
        """Apply pooled maxima, keeping the previous scale for inactive projections."""
        scales, buckets = zip(*self._pairs())
        updated = torch.where(
            maxima > 0.0,
            maxima.clamp(min=_MIN_SCALE_AMAX) * (1.0 / _FP8_E4M3_MAX),
            torch.stack(scales),
        )
        for scale, value in zip(scales, updated.unbind(), strict=True):
            scale.copy_(value)
        for buf in buckets:
            buf.zero_()
        for st in self.states:
            st.scale_epoch += 1
            st.invalidate_weight_cache()

    def state_dict(self) -> dict:
        # Include in-flight maxima so an evaluation pass can be rolled back
        # even between micro-batches. Stacking gives a detached snapshot.
        scales, buckets = zip(*self._pairs())
        return {
            "scales": torch.stack(scales),
            "buckets": torch.stack(buckets),
            "projections": [
                (st.fwd_initialized, st.bwd_initialized, st.scale_epoch)
                for st in self.states
            ],
            "shared": [sh.initialized for sh in self.shared],
        }

    @torch.no_grad()
    def load_state_dict(self, state) -> None:
        device = self.states[0].sx.device
        scales = state["scales"].to(device)
        buckets = state["buckets"].to(device)
        for (scale, buf), value, saved in zip(
            self._pairs(), scales, buckets, strict=True
        ):
            scale.copy_(value)
            buf.copy_(saved)
        for st, flags in zip(self.states, state["projections"], strict=True):
            st.fwd_initialized, st.bwd_initialized, st.scale_epoch = flags
            st.invalidate_weight_cache()
        for sh, initialized in zip(self.shared, state["shared"], strict=True):
            sh.initialized = initialized
