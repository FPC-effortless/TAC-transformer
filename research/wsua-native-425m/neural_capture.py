"""Bounded optional PyTorch activation capture and substitution.

Trusted, synchronous, single-process inference only. No implicit state reset,
checkpoint loading, training, or claim of causal interpretation.
"""

from __future__ import annotations

from contextlib import ExitStack


def inspect_forward(
    model, forward, *, module_names, patches=None, max_values=65536, max_calls=128
):
    """Run a caller-owned no-argument forward and capture selected tensor outputs.

    Patches map (module name, zero-based invocation index) to a detached tensor.
    Captures are independent CPU float64 copies of *effective* outputs, after
    substitution. Only dense real floating tensor outputs are supported.
    Caller resets recurrent/cache state and RNG for every arm. Hooks are removed
    on success or failure. Any model side effects are not rolled back.
    """
    import torch

    if type(max_values) is not int or not 1 <= max_values <= 1_000_000:
        raise ValueError("invalid capture budget")
    if type(max_calls) is not int or not 1 <= max_calls <= 1024:
        raise ValueError("invalid call budget")
    names = list(module_names)
    if (not names or len(names) > max_calls
            or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("invalid selected module names")
    modules = dict(model.named_modules())
    if any(name not in modules for name in names):
        raise ValueError("unknown selected module")
    if any(module.training for module in modules.values()):
        raise ValueError("explicit eval mode required")
    patches = dict(patches or {})
    if any(
        not isinstance(key, tuple) or len(key) != 2 or key[0] not in names
        or type(key[1]) is not int or not 0 <= key[1] < max_calls
        or not isinstance(value, torch.Tensor) or value.requires_grad
        for key, value in patches.items()
    ):
        raise ValueError("invalid patch declaration")
    counts = dict.fromkeys(names, 0)
    captures = []
    used = set()
    values = 0

    def make_hook(name):
        def hook(module, inputs, output):
            nonlocal values
            index = counts[name]
            counts[name] += 1
            if sum(counts.values()) > max_calls:
                raise ValueError("capture call budget exceeded")
            if (not isinstance(output, torch.Tensor) or output.layout != torch.strided
                    or not output.is_floating_point()):
                raise ValueError("unsupported selected output")
            if values + output.numel() > max_values:
                raise ValueError("capture value budget exceeded")
            if not torch.isfinite(output).all().item():
                raise ValueError("nonfinite selected output")
            key = (name, index)
            effective = output
            if key in patches:
                patch = patches[key]
                if (patch.shape != output.shape or patch.dtype != output.dtype
                        or patch.device != output.device or patch.layout != output.layout
                        or not torch.isfinite(patch).all().item()):
                    raise ValueError("patch must match shape, dtype and device")
                effective = patch.detach().clone()
                used.add(key)
            copy = effective.detach().to(device="cpu", dtype=torch.float64).contiguous()
            flat = copy.reshape(-1).tolist()
            values += len(flat)
            captures.append({
                "module": name, "invocation": index, "shape": list(output.shape),
                "dtype": str(output.dtype), "device": str(output.device),
                "patched": key in used, "vector": flat,
            })
            return effective if key in used else None
        return hook

    with ExitStack() as stack:
        for name in names:
            handle = modules[name].register_forward_hook(make_hook(name))
            stack.callback(handle.remove)
        with torch.no_grad():
            result = forward()
    return {
        "schema": "trainlab.neural-capture.v1",
        "capture_status": "TESTED" if all(counts.values()) and used == set(patches)
        else "INCONCLUSIVE",
        "scientific_qualification": "NOT_QUALIFIED",
        "captures": captures,
        "invocations": counts,
        "values": values,
        "missing_patches": [
            {"module": name, "invocation": index} for name, index in sorted(set(patches) - used)
        ],
        "result": result,
    }
