"""Opt-in, one-thread prefetch for native training and validation.

After sampler.set_epoch(epoch, skip=batch_offset * plan.batch_size), replace
the epoch's iterator assignment with 'with prefetch(loader, depth=1) as iterator:'
and put the entire existing inner loop inside that context. Keep next(iterator)
and its timing on the main thread. Exit the context before changing epochs,
reusing the loader, or restoring RNG state. Never checkpoint iterator state:
resume from completed optimizer updates only. A fresh iterator advances the
loader's private generator once, exactly as in the serial trainer. Its base
seed is unused with zero workers. Prefetched batches are disposable.

Only immutable, deterministic native CPU inputs are supported. No concurrent
iteration, dataset mutations, random transforms, custom collation, or device
transfers on the producer. Closing waits for an in-flight batch to finish;
a permanently blocked dataset cannot be interrupted safely by a Python thread.
"""
from collections import deque
from contextlib import closing, contextmanager
from itertools import islice
from threading import Condition, Thread, current_thread, main_thread

import torch
from torch.utils.data import BatchSampler, DataLoader, default_collate

from data.windows import Series, UniformWindowSampler, Windows


_active = set()  # Accessed exclusively by main-thread context entry and exit.


def _check(loader, depth):
    if current_thread() is not main_thread():
        raise RuntimeError("Create native iterators on the main thread")
    if type(depth) is not int or depth < 1:
        raise ValueError("Expected a positive batch buffer depth")
    if (type(loader) is not DataLoader or loader.num_workers != 0 or loader.pin_memory
            or type(loader.dataset) is not Windows or loader.dataset.partition != "train"
            or not loader.dataset.augment or loader.dataset.withhold
            or any(type(s) is not Series for s in loader.dataset.series)
            or type(loader.sampler) is not UniformWindowSampler
            or type(loader.batch_sampler) is not BatchSampler
            or loader.batch_sampler.sampler is not loader.sampler
            or loader.collate_fn is not default_collate
            or not isinstance(loader.generator, torch.Generator)
            or loader.generator is torch.random.default_generator
            or loader.generator.device.type != "cpu"):
        raise ValueError("Expected the deterministic native single-process training loader")
    if _active:
        raise RuntimeError("Another native producer is active")


@contextmanager
def prefetch(loader, *, depth=1):
    """Yield an ordered iterator. At most depth batches are queued or in flight."""
    _check(loader, depth)
    # DataLoader initializes its base seed here. Never do this on the worker.
    with _ordered(loader, iter(loader), depth) as iterator:
        yield iterator


@contextmanager
def training_segments(loader, *, update, cycle_updates):
    """Join the training producer before yielding each validation boundary batch."""
    _check(loader, 1)
    if type(update) is not int or update < 0 or type(cycle_updates) is not int or cycle_updates < 1:
        raise ValueError("Invalid training segment")
    source = iter(loader)  # One base-seed draw per epoch, even across cycles.

    def segments():
        remaining = len(loader)
        done = update
        while remaining:
            count = min(remaining, cycle_updates - done % cycle_updates)
            # Never speculate across a validation. Keep the same sampler iterator.
            with _ordered(loader, islice(source, count), 1) as iterator:
                for _ in range(count - 1):
                    yield next(iterator)
                last = next(iterator)
            yield last
            del last
            remaining -= count
            done += count

    with closing(segments()) as iterator:
        yield iterator


@contextmanager
def validation_batches(data, batch_size):
    """Only original validation Windows, sequential, no pinning or tail drop."""
    from trainers.native_run import validation_scenario
    if (current_thread() is not main_thread() or _active or type(data) is not Windows
            or data.partition != "validation" or data.augment or data.withhold
            or any(type(s) is not Series or s.partition != "validation" for s in data.series)
            or validation_scenario(data) is not None):
        raise ValueError("Expected idle, deterministic native validation")
    # Match evaluate's global CPU base-seed draw on the main thread. A private
    # generator here would silently change the post-validation training RNG.
    loader = DataLoader(data, batch_size=batch_size)
    with _ordered(loader, iter(loader), 1) as iterator:
        yield iterator


@contextmanager
def _ordered(loader, source, depth):
    condition = Condition()
    ready = deque()
    closed = done = False
    failure = None

    def produce():
        nonlocal done, failure
        try:
            while True:
                with condition:
                    condition.wait_for(lambda: closed or len(ready) < depth)
                    if closed:
                        return
                batch = next(source)
                with condition:
                    if closed:
                        return
                    ready.append(batch)
                    del batch
                    condition.notify()
        except StopIteration:
            pass
        except BaseException as error:
            failure = error
        finally:
            with condition:
                done = True
                condition.notify_all()

    def consume():
        while True:
            with condition:
                condition.wait_for(lambda: ready or done or closed)
                if closed:
                    return
                if not ready:
                    if failure is not None:
                        raise failure
                    return
                batch = ready.popleft()
                condition.notify()
            yield batch
            del batch

    worker = Thread(target=produce, name="native-prefetch")
    iterator = consume()
    _active.add(loader.sampler)
    try:
        worker.start()
        yield iterator
    finally:
        with condition:
            closed = True
            ready.clear()
            condition.notify_all()
        if worker.ident is not None:
            worker.join()
        iterator.close()
        _active.remove(loader.sampler)
