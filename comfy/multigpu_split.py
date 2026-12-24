"""Shares the work of ONE generation between several GPUs.

ComfyUI's multi-GPU copies of a model (comfy.multigpu.create_multigpu_deepclones) normally run different conds. The helpers here let a model split a single
call instead: every GPU runs one thread with its own copy of the model, and the threads swap tensors through Exchange or take work items from ordered_map().
A model takes part by having a 'multigpu_split(split)' context manager method, see comfy.ldm.minimax.parallel for the MiniMax H3 ones."""
from __future__ import annotations

import collections
import contextlib
import logging
import threading

import torch

import comfy.model_management
import comfy.multigpu
import comfy.multigpu_pins

_pools = {}
_pools_lock = threading.Lock()


def thread_pool(devices):
    """The worker threads for these extra GPUs, made once and kept, so kernel caches and per-thread state stay warm."""
    key = tuple(str(device) for device in devices)
    with _pools_lock:
        if key not in _pools:
            _pools[key] = comfy.multigpu.MultiGPUThreadPool(list(devices))
        return _pools[key]


def usable_devices(patcher, max_gpus=0):
    """How many GPUs 'patcher''s work can be shared by, at most 'max_gpus' (0: all)."""
    devices = [d for d in comfy.model_management.get_all_torch_devices(exclude_current=False) if d.type == "cuda"]
    if patcher.load_device.type != "cuda":
        return 1
    return len(devices) if max_gpus <= 0 else min(max_gpus, len(devices))


def split_patcher(patcher, max_gpus=0):
    """A clone of 'patcher' with a copy of its model on every other GPU. The copies stream their weights from the main model's RAM."""
    count = usable_devices(patcher, max_gpus)
    if count < 2:
        logging.warning("Multi-GPU: only one usable GPU is visible to ComfyUI, not splitting %s.", patcher.model.__class__.__name__)
        return patcher
    patcher = comfy.multigpu.create_multigpu_deepclones(patcher, count, reuse_loaded=True)
    comfy.multigpu_pins.share_pins(patcher, patcher.get_additional_models_with_key("multigpu"))
    return patcher


@contextlib.contextmanager
def split_work(patcher):
    """While this is active, the model of 'patcher' splits its calls over the GPUs that hold a copy of it. Does nothing if there are none."""
    clones = patcher.get_additional_models_with_key("multigpu")
    enable = getattr(patcher.model, "multigpu_split", None)
    if len(clones) == 0 or enable is None or patcher.load_device.type != "cuda":
        yield
        return
    clones = sorted(clones, key=lambda clone: clone.load_device.index or 0)
    devices = [patcher.load_device] + [clone.load_device for clone in clones]
    comfy.multigpu_pins.resume_sharing()
    with enable(Split(devices, [patcher.model] + [clone.model for clone in clones], thread_pool(devices[1:]))):
        yield


def weighted_ranges(total, weights):
    """Splits 'total' items into contiguous (start, stop) ranges sized in proportion to 'weights', at least one item each."""
    count = len(weights)
    weight_sum = sum(weights)
    ranges = []
    start = 0
    used = 0.0
    for i, weight in enumerate(weights):
        used += weight
        stop = total if i == count - 1 else int(round(total * used / weight_sum))
        stop = min(max(stop, start + 1), total - (count - 1 - i))
        ranges.append((start, stop))
        start = stop
    return ranges


def _to(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, (list, tuple)):
        return type(value)(_to(v, device) for v in value)
    if isinstance(value, dict):
        return {k: _to(v, device) for k, v in value.items()}
    return value


class Split:
    """The GPUs that share one model call. Rank 0 is the main GPU, run by the calling thread. 'models' holds each rank's copy of the model."""

    def __init__(self, devices, models, pool):
        self.devices = devices
        self.models = models
        self.pool = pool
        self.count = len(devices)

    def run(self, fn, on_error=None):
        """Runs fn(rank) for every rank at the same time and returns the results. 'on_error' must wake up ranks that wait for the one that failed."""
        # grad modes are per thread: the workers get the caller's
        inference = torch.is_inference_mode_enabled()

        def call(rank):
            try:
                with torch.inference_mode() if inference else torch.no_grad():
                    if rank != 0:
                        comfy.model_management.set_torch_device(self.devices[rank])
                    return fn(rank)
            except BaseException:
                if on_error is not None:
                    on_error()
                raise

        for rank in range(1, self.count):
            self.pool.submit(self.devices[rank], call, rank)
        errors = []
        results = [None] * self.count
        try:
            results[0] = call(0)
        except BaseException as e:
            errors.append(e)
        for rank in range(1, self.count):
            results[rank], error = self.pool.get_result(self.devices[rank])
            if error is not None:
                errors.append(error)
        if len(errors) > 0:
            # a broken barrier only means another rank failed first: report the real cause
            real = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
            raise (real[0] if len(real) > 0 else errors[0])
        return results

    def ordered_map(self, count, fn):
        """Yields fn(rank, i) for i in range(count), in order and on the main GPU. Each GPU takes the next item whenever it is free."""
        state = threading.Condition()
        results = {}
        status = {"next": 0, "delivered": 0, "stop": False}
        window = 3 * self.count
        inference = torch.is_inference_mode_enabled()

        def take(wait):
            with state:
                while not status["stop"] and status["next"] < count:
                    if status["next"] < status["delivered"] + window:
                        status["next"] += 1
                        return status["next"] - 1
                    if not wait:
                        return None
                    state.wait()
            return None

        def work(rank, i, queued):
            out = _to(fn(rank, i), self.devices[0])
            # GPU work is queued, not finished: stay at most one item ahead, so that a slow card really takes fewer items
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.devices[rank]))
            queued.append(event)
            if len(queued) > 1:
                queued.popleft().synchronize()
            with state:
                results[i] = out
                state.notify_all()

        def worker(rank):
            queued = collections.deque()
            try:
                with torch.inference_mode() if inference else torch.no_grad():
                    comfy.model_management.set_torch_device(self.devices[rank])
                    while (i := take(True)) is not None:
                        work(rank, i, queued)
            except BaseException:
                with state:
                    status["stop"] = True
                    state.notify_all()
                raise

        for rank in range(1, self.count):
            self.pool.submit(self.devices[rank], worker, rank)
        queued = collections.deque()
        finished = False
        try:
            for wanted in range(count):
                while True:
                    with state:
                        if wanted in results or status["stop"]:
                            break
                    i = take(False)
                    if i is not None:
                        work(0, i, queued)
                        continue
                    with state:
                        if wanted not in results and not status["stop"]:
                            state.wait()
                with state:
                    if wanted not in results:
                        break
                    out = results.pop(wanted)
                    status["delivered"] += 1
                    state.notify_all()
                yield out
                del out
            else:
                finished = True
        finally:
            with state:
                status["stop"] = True
                state.notify_all()
            errors = [self.pool.get_result(self.devices[rank])[1] for rank in range(1, self.count)]
            errors = [e for e in errors if e is not None]
            if len(errors) > 0 and not finished:
                raise errors[0]


_copy_streams = {}
_copy_streams_lock = threading.Lock()


def copy_streams(source, dest):
    """The (send, receive) side streams for copies from device 'source' to device 'dest', made once and reused."""
    with _copy_streams_lock:
        streams = _copy_streams.get((source, dest))
        if streams is None:
            streams = (torch.cuda.Stream(device=source), torch.cuda.Stream(device=dest))
            _copy_streams[(source, dest)] = streams
        return streams


class Exchange:
    """All-to-all swaps between the per-GPU threads of one split call.

    Every buffer is allocated and freed by the thread of the GPU it lives on, on that GPU's compute stream. Copies run on side streams and are ordered with
    CUDA events, so no thread blocks on GPU work and copies overlap with computing:
    - a receiver allocates its buffers up front, then queues copies that wait for the sender's pieces and for its own buffers;
    - compute reads a received buffer only after that copy's event;
    - a sender keeps its pieces until release(), which makes its compute stream wait for every receiver's copies before the pieces are freed."""

    def __init__(self, devices):
        self.devices = devices
        self.count = len(devices)
        self.barrier = threading.Barrier(self.count)
        # slots[source][dest] = [(piece or None, event after which it is written), ...]
        self.slots = [None] * self.count
        # done[source][dest] = event that passes once every copy 'dest' made of the pieces of 'source' has finished
        self.done = [[None] * self.count for _ in range(self.count)]

    def agree(self, decide):
        """Every rank calls this at the same point: one of them runs decide(), and all get its result."""
        if self.barrier.wait() == 0:
            self.decision = decide()
        self.barrier.wait()
        return self.decision

    def swap(self, rank, outgoing, buffers, buffers_ready):
        """'outgoing[dest]' lists the (piece, event) pairs for rank 'dest': piece is on this rank's device and written once the event, recorded on this
        rank's compute stream, has passed (None: nothing to send). 'buffers[source][c]' is where piece c from 'source' lands (None if there is none, or for
        this rank), allocated on this rank's compute stream before 'buffers_ready' was recorded on it. Returns 'events[source][c]': compute must wait for it
        before reading 'buffers[source][c]'."""
        self.slots[rank] = outgoing
        self.barrier.wait()
        device = self.devices[rank]
        events = [None] * self.count
        # start with the next rank, so the senders are spread out instead of everyone reading rank 0 first
        for step in range(1, self.count):
            source = (rank + step) % self.count
            send, receive = copy_streams(self.devices[source], device)
            receive.wait_event(buffers_ready)
            received = []
            last = None
            for c, (piece, ready) in enumerate(self.slots[source][rank]):
                if piece is None or piece.shape[0] == 0:
                    received.append(None)
                    continue
                send.wait_event(ready)
                # a cross-device copy runs on the source device's current stream and syncs with the destination's: point both at the side streams
                with torch.cuda.stream(send), torch.cuda.stream(receive):
                    buffers[source][c].copy_(piece, non_blocking=True)
                last = torch.cuda.Event()
                last.record(receive)
                received.append(last)
            piece = None
            events[source] = received
            # copies on one receive stream finish in order, so the last event covers them all
            self.done[source][rank] = last
        return events

    def release(self, rank):
        """After a swap: once every rank has queued its copies, makes this rank's compute stream wait for the copies of its pieces and drops them
        from the exchange. The caller then drops its own references, so the pieces are freed on this thread, in stream order after the copies."""
        self.barrier.wait()
        compute = torch.cuda.current_stream(self.devices[rank])
        for dest in range(self.count):
            event = self.done[rank][dest]
            if event is not None:
                compute.wait_event(event)
            self.done[rank][dest] = None
        self.slots[rank] = None

    def move_rows(self, rank, x, old, new):
        """'x' holds rows old[rank] of a sequence whose rows are spread over the GPUs. Returns rows new[rank]."""
        if old == new:
            return x
        compute = torch.cuda.current_stream(x.device)
        a, b = old[rank]
        start, stop = new[rank]

        def overlap(first, second):
            return max(first[0], second[0]), min(first[1], second[1])

        outgoing = []
        for dest in range(self.count):
            lo, hi = overlap(old[rank], new[dest])
            outgoing.append([(x[lo - a:hi - a] if lo < hi and dest != rank else None, None)])
        buffers = []
        for source in range(self.count):
            lo, hi = overlap(old[source], new[rank])
            buffers.append([x.new_empty((hi - lo,) + x.shape[1:]) if lo < hi and source != rank else None])
        ready = torch.cuda.Event()
        ready.record(compute)
        outgoing = [[(piece, ready) for piece, _ in pieces] for pieces in outgoing]
        events = self.swap(rank, outgoing, buffers, ready)
        parts = []
        for source in range(self.count):
            lo, hi = overlap(old[source], new[rank])
            if lo >= hi:
                continue
            if source == rank:
                parts.append(x[lo - a:hi - a])
            else:
                compute.wait_event(events[source][0])
                parts.append(buffers[source][0])
        result = torch.cat(parts, dim=0)
        self.release(rank)
        return result

    def abort(self):
        self.barrier.abort()


class Balancer:
    """Tracks how fast each GPU does each kind of work, to size its shares.

    GPUs record CUDA timing events around their own work, which waits on neither another GPU nor weight loading, so the times show each card's real speed.
    That changes while a generation runs: cards that get hot or reach a power limit clock down, and by different amounts for different kinds of work."""

    def __init__(self, count, kinds):
        self.count = count
        # units of work per millisecond, by kind and rank; None until measured
        self.rates = {kind: [None] * count for kind in kinds}
        self.samples = [collections.deque() for _ in range(count)]
        self.lock = threading.Lock()

    @contextlib.contextmanager
    def timed(self, rank, kind, units, stream):
        """Times the work queued on 'stream' inside this context."""
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        yield
        end.record(stream)
        self.samples[rank].append((kind, units, start, end))

    def collect(self):
        """Folds in the timings of all work that has finished by now."""
        with self.lock:
            for rank in range(self.count):
                done = {}
                while len(self.samples[rank]) > 0 and self.samples[rank][0][3].query():
                    kind, units, start, end = self.samples[rank].popleft()
                    total = done.setdefault(kind, [0.0, 0.0])
                    total[0] += units
                    total[1] += start.elapsed_time(end)
                for kind, (units, elapsed) in done.items():
                    if elapsed <= 0:
                        continue
                    old = self.rates[kind][rank]
                    self.rates[kind][rank] = units / elapsed if old is None else 0.4 * old + 0.6 * units / elapsed

    def drop_samples(self):
        """Forgets work that was queued but not timed to the end, such as that of a call that failed."""
        for samples in self.samples:
            samples.clear()

    def speeds(self, kind):
        """Relative speed of each GPU for 'kind', averaging 1. All 1 until every GPU has been measured."""
        rates = self.rates[kind]
        if any(rate is None for rate in rates):
            return [1.0] * self.count
        mean = sum(rates) / self.count
        # never give one GPU less than a tenth of an even share
        return [max(rate / mean, 0.1) for rate in rates]
