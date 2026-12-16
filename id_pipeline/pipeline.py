"""The pipeline: a list of steps run in order on one shared Context.

Same interface as the crop project's pipeline (Step.name, Step.run(ctx), StepError),
so these steps can later run after its crop and orientation steps unchanged."""

import time

from .context import Context


class StepError(Exception):
    """Raised inside a step when it cannot do its job (e.g. no text found)."""


class Step:
    """One piece of work: reads inputs from ctx, writes its outputs into ctx. Never calls another step."""

    name = "step"

    def run(self, ctx: Context) -> None:
        raise NotImplementedError


class Pipeline:
    """Runs the steps in order and stops at the first one that fails."""

    def __init__(self, steps):
        self.steps = list(steps)

    def run(self, image, image_path=None) -> Context:
        ctx = Context(image=image, image_path=image_path)
        for step in self.steps:
            start = time.perf_counter()
            try:
                step.run(ctx)
            except StepError as e:                     # expected: the step says why it can't go on
                ctx.failed_step, ctx.error, ctx.error_kind = step.name, str(e), "step"
            except Exception as e:                     # a bug: keep the exception type to find it
                ctx.failed_step, ctx.error, ctx.error_kind = step.name, f"{type(e).__name__}: {e}", "internal"
            ctx.timings_ms[step.name] = (time.perf_counter() - start) * 1000
            if not ctx.ok:
                break
        return ctx
