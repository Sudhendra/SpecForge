"""Delayed scales travel with training state and are pooled by the runner."""

import importlib.util
import unittest

import torch
import torch.distributed as dist

from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.contracts import StepContext
from specforge.training.frame import run_window
from specforge.training.program import program_spec
from specforge.training.runner import DataParallelRunner
from tests.test_algorithms.test_objective_contracts import build_runtime, training_batch
from tests.test_runtime._fixtures import spawn_gloo

requires_triton = unittest.skipUnless(
    importlib.util.find_spec("triton"), "the FP8 kernels module requires Triton"
)


def _runner(scales):
    cfg, runtime = build_runtime("DFlash2DraftModel")
    runtime.draft_model.delayed_scales = scales
    backend = FSDPTrainingBackend(ParallelConfig())
    backend.prepare_model(runtime, wrap=False)
    backend.set_optimizer(torch.optim.SGD(runtime.parameters(), lr=0.0))
    runner = DataParallelRunner(runtime, backend, program_spec(runtime))
    return runner, [TrainBatch(["s"], "dflash2", training_batch(cfg))]


def _fp8_scales():
    # The CUDA projections' scale buffers, on the CPU: the forward stays eager,
    # so Gloo can pool them.
    from specforge.modeling.draft.layers.fp8_triton import (
        DelayedFP8Scales,
        DelayedFP8State,
        _SharedInputScale,
    )

    state = DelayedFP8State("cpu")
    shared = _SharedInputScale.create("cpu")
    return DelayedFP8Scales([state], [shared]), state, shared


class _StandInScales:
    """Local maxima the test sets; saturation is the largest pooled one."""

    def __init__(self, maxima):
        self.local = torch.tensor(maxima)
        self.updates = 0

    def maxima(self):
        return self.local.clone()

    def saturation(self, maxima):
        return maxima.amax()

    def update(self, maxima):
        self.updates += 1


def _pool_maxima(rank, world, out_dir):
    scales, state, shared = _fp8_scales()
    runner, window = _runner(scales)
    state.ax[0] = 448 * (rank + 1)
    state.aw[1] = 448 * (world - rank)
    shared.ax[2] = 448 * (rank + 3)
    metrics = run_window(runner, window, StepContext(accumulation_steps=1))
    return (
        state.sx.item(),
        state.sw.item(),
        shared.sx.item(),
        state.scale_epoch,
        metrics.materialize()["fp8/max_saturation"],
    )


class DelayedScalesTest(unittest.TestCase):
    def test_step_reports_saturation_and_refuses_a_non_finite_maximum(self):
        scales = _StandInScales([0.5, 2.0])
        runner, window = _runner(scales)
        metrics = run_window(runner, window, StepContext(accumulation_steps=1))
        self.assertEqual(metrics.materialize()["fp8/max_saturation"], 2.0)
        self.assertEqual(scales.updates, 1)
        for value in (float("inf"), float("nan")):
            with self.subTest(maximum=value):
                scales = _StandInScales([0.5, value])
                runner, window = _runner(scales)
                with self.assertRaisesRegex(FloatingPointError, "non-finite"):
                    run_window(runner, window, StepContext(accumulation_steps=1))
                self.assertEqual(scales.updates, 0)

    @requires_triton
    def test_saturation_is_the_maximum_over_the_range_its_scale_covers(self):
        scales, state, shared = _fp8_scales()
        state.sx.fill_(0.5)
        maxima = torch.zeros(4)
        maxima[0] = 448
        maxima[3] = 0.5
        self.assertEqual(scales.saturation(maxima).item(), 2.0)
        maxima[1] = float("inf")
        self.assertFalse(scales.saturation(maxima).isfinite())

    @requires_triton
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "requires Gloo"
    )
    def test_optimizer_step_pools_each_maximum_across_ranks(self):
        self.assertEqual(spawn_gloo(_pool_maxima), [(2, 2, 4, 1, 1792)] * 2)

    @requires_triton
    def test_evaluation_and_resume_preserve_training_scales(self):
        scales, state, shared = _fp8_scales()
        runner, _ = _runner(scales)
        state.fwd_initialized = shared.initialized = True
        state.ax[0] = 448
        state.ag[2] = 896
        shared.ax[1] = 1344
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with runner.evaluation():
                state.ax.fill_(1e6)
                shared.ax.fill_(1e6)
                state.bwd_initialized = True
                state.sw.fill_(42)
                raise RuntimeError("interrupted")
        scales.update(scales.maxima())
        self.assertEqual(state.sx, 1)
        self.assertEqual(state.sg, 2)
        self.assertAlmostEqual(shared.sx.item(), 3, places=6)
        self.assertAlmostEqual(state.sw.item(), 1 / 448)
        saved = runner.checkpoint_state()
        self.assertFalse(any("delayed_scales" in k for k in saved.draft))
        state.sx.zero_()
        restored_scales, restored, inputs = _fp8_scales()
        resumed, _ = _runner(restored_scales)
        resumed.load_resume(saved.rank)
        self.assertTrue(restored.fwd_initialized)
        self.assertFalse(restored.bwd_initialized)
        self.assertTrue(inputs.initialized)
        self.assertEqual(restored.scale_epoch, 1)
        self.assertEqual(restored.sx, 1)
        self.assertEqual(restored.sg, 2)
        self.assertAlmostEqual(inputs.sx.item(), 3, places=6)
        # A weights-only step-0 checkpoint has no rank state to restore.
        resumed.load_resume({})
        self.assertEqual(restored.sx, 1)
