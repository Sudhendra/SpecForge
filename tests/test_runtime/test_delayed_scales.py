"""Delayed scales travel with training state and are pooled by the runner."""

import unittest

import torch
import torch.distributed as dist

from specforge.modeling.draft.layers.fp8_triton import (
    DelayedFP8Scales,
    DelayedFP8State,
    _SharedInputScale,
)
from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.contracts import StepContext
from specforge.training.frame import run_window
from specforge.training.program import program_spec
from specforge.training.runner import DataParallelRunner
from tests.test_algorithms.test_objective_contracts import build_runtime, training_batch
from tests.test_runtime._fixtures import spawn_gloo


def _runner():
    cfg, runtime = build_runtime("DFlash2DraftModel")
    # Record the same scale buffers as the CUDA projections, leaving the
    # actual forward on the CPU so we can also exercise Gloo.
    state = DelayedFP8State("cpu")
    shared = _SharedInputScale.create("cpu")
    draft = runtime.draft_model
    draft._fp8_bundle = (state, shared)
    draft.delayed_scales = DelayedFP8Scales(draft)
    backend = FSDPTrainingBackend(ParallelConfig())
    backend.prepare_model(runtime, wrap=False)
    backend.set_optimizer(torch.optim.SGD(runtime.parameters(), lr=0.0))
    runner = DataParallelRunner(runtime, backend, program_spec(runtime))
    return runner, state, shared, cfg


def _pool_maxima(rank, world, out_dir):
    runner, state, shared, cfg = _runner()
    state.ax[0] = 448 * (rank + 1)
    state.aw[1] = 448 * (world - rank)
    shared.ax[2] = 448 * (rank + 3)
    window = [TrainBatch(["s"], "dflash2", training_batch(cfg))]
    run_window(runner, window, StepContext(accumulation_steps=1))
    return state.sx.item(), state.sw.item(), shared.sx.item(), state.scale_epoch


class DelayedScalesTest(unittest.TestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "requires Gloo"
    )
    def test_optimizer_step_pools_each_maximum_across_ranks(self):
        self.assertEqual(spawn_gloo(_pool_maxima), [(2, 2, 4, 1)] * 2)

    def test_evaluation_and_resume_preserve_training_scales(self):
        runner, state, shared, _ = _runner()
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
        scales = runner.program.delayed_scales
        scales.update(scales.maxima())
        self.assertEqual(state.sx, 1)
        self.assertEqual(state.sg, 2)
        self.assertAlmostEqual(shared.sx.item(), 3, places=6)
        self.assertAlmostEqual(state.sw.item(), 1 / 448)
        saved = runner.checkpoint_state()
        self.assertFalse(any("delayed_scales" in k for k in saved.draft))
        state.sx.zero_()
        resumed, restored, inputs, _ = _runner()
        resumed.load_resume(saved.rank)
        self.assertTrue(restored.fwd_initialized)
        self.assertFalse(restored.bwd_initialized)
        self.assertTrue(inputs.initialized)
        self.assertEqual(restored.scale_epoch, 1)
        self.assertEqual(restored.sx, 1)
        self.assertEqual(restored.sg, 2)
        self.assertAlmostEqual(inputs.sx.item(), 3, places=6)
