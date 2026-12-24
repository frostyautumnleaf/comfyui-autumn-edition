"""Lets the per-GPU copies of one model stream their weights from the main model's pinned RAM.

Without this every copy pins, and reads from disk, its own weights: a 40 GB model on three GPUs would need 120 GB of RAM.

A copy uses a pin only after the transfer that filled it has finished on the GPU, which means the RAM side is complete. Until then the copy reads that
weight from the model file, without pinning. Before pins are freed or reused (under RAM pressure), sharing pauses and every transfer already queued
from a pin finishes first."""
from __future__ import annotations

import threading
import time
import weakref

import torch

# On a module of a copy: weakref to the main model's module whose pinned weights it reads.
PIN_SOURCE = "_multigpu_pin_source"
# On a pinned weight buffer: (event, weight) recorded when it was last filled, with the weight it was filled from.
PIN_FILLED = "_multigpu_pin_filled"
CALLBACK_KEY = "multigpu_pin_sharing"


class _State:
    lock = threading.RLock()
    # thread id -> pin handed to a weight load that has not queued its transfer yet
    pending = {}
    # thread id -> True right after a copy was refused its own pin, so the lookup that follows returns nothing either
    refused = {}
    paused = False
    # False until the first copy exists, so single-GPU runs skip all of this
    active = False


def source_of(module):
    """The main model module whose pins 'module' (part of a copy) reads, or None to use the module's own pins."""
    if not _State.active:
        return None
    ref = module.__dict__.get(PIN_SOURCE)
    pin_state = module.__dict__.get("_pin_state")
    if ref is None or pin_state is None or pin_state.get("writable", False):
        return None
    return ref()


def shared_pin(source, subset):
    """'source''s pin for 'subset' if it is registered and completely filled from the weight it holds now, else None."""
    thread = threading.get_ident()
    with _State.lock:
        _State.pending.pop(thread, None)
        if _State.refused.pop(thread, False) or _State.paused:
            return None
        source_state = source.__dict__.get("_pin_state")
        pins = source.__dict__.get("_pins")
        module_pin = None if pins is None else pins.get(subset)
        if source_state is None or source_state.get("writable", False) or module_pin is None or not module_pin.get("registered", False):
            return None
        pin = module_pin.get("pin")
        filled = getattr(pin, PIN_FILLED, None)
        if filled is None or filled[1] is not source.weight or not filled[0].query():
            return None
        _State.pending[thread] = pin
        return pin


def refuse_pin():
    """A copy asked to pin its own weight: it does not get to, and its next pin lookup returns nothing."""
    with _State.lock:
        _State.refused[threading.get_ident()] = True


def stop_sharing():
    """Pinned weights are about to be freed or reused: stop handing them out, and let every transfer already queued from them finish."""
    if not _State.active:
        return
    thread = threading.get_ident()
    with _State.lock:
        _State.paused = True
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with _State.lock:
            waiting = any(t != thread for t in _State.pending)
        if not waiting:
            break
        time.sleep(0.001)
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def resume_sharing():
    """Called where no pins can be in the middle of being freed: an earlier pause is over."""
    with _State.lock:
        _State.paused = False


def fill_started(pin):
    """'pin' is about to be refilled: not readable by the copies until that fill's transfer has finished."""
    if _State.active:
        with _State.lock:
            if hasattr(pin, PIN_FILLED):
                delattr(pin, PIN_FILLED)


def fill_queued(pin, weight, stream, device):
    """The transfer that also fills 'pin' from 'weight' has been queued on 'stream' (or on the current stream of 'device')."""
    if not _State.active:
        return
    event = torch.cuda.Event()
    event.record(stream if stream is not None else torch.cuda.current_stream(device))
    setattr(pin, PIN_FILLED, (event, weight))
    # only the main model fills pins, and any eviction that paused sharing has finished by now
    resume_sharing()


def read_queued(tensors):
    """A transfer that reads 'tensors' has been queued: if it reads a shared pin, that pin is no longer waiting to be used."""
    if not _State.active:
        return
    thread = threading.get_ident()
    pending = _State.pending.get(thread)
    if pending is not None and len(tensors) > 0 and tensors[0] is pending:
        with _State.lock:
            _State.pending.pop(thread, None)


def _before_ram_unload(patcher):
    stop_sharing()


def share_pins(patcher, clones):
    """Points every weight module of 'clones' (patchers of copies of the same model) at the matching module of 'patcher''s model."""
    import comfy.patcher_extension
    _State.active = True
    main_modules = dict(patcher.model.named_modules())
    for clone in clones:
        for name, module in clone.model.named_modules():
            source = main_modules.get(name)
            if source is not None and source is not module and type(source).__qualname__ == type(module).__qualname__ and "weight" in module._parameters:
                module.__dict__[PIN_SOURCE] = weakref.ref(source)
    patcher.remove_callbacks_with_key(comfy.patcher_extension.CallbacksMP.ON_UNLOAD_RAM, CALLBACK_KEY)
    patcher.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_UNLOAD_RAM, CALLBACK_KEY, _before_ram_unload)
