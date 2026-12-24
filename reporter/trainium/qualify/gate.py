"""
Device gate for one Trainium adapter

    python -m reporter.trainium.qualify.gate --task mouse_tx --model phylogpn --output gate/phylogpn

The gate builds the model twice from the same resolved run: once on the host with the
adapter's host kernels, and once on a Neuron core with the full adapter. Both start
from the same weights and see the same rows. The device passes when:

1. every block of the backbone and the head, given the host's own input and incoming
   gradient, returns the host's output, parameter gradients and input gradient
   (`replay_components`),
2. validation outputs, the training loss and the gradient of every trainable tensor
   match the host end to end (a gradient may also differ by up to twice the host's
   own noise floor, see `gradient_floor`),
3. the trainable weights after three optimizer updates match the host,
4. the loss on a few rows falls below its starting value within eight training-mode updates, and
5. a checkpoint taken on the device resumes to the same next update.

It also records the operations that fell back to the host CPU and fails on any
outside `ALLOWED_FALLBACKS`. Only training and validation rows are read. `result.json`
in the output folder holds every measurement.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
import traceback
from pathlib import Path

import torch

# Agreement required between host and device. bfloat16 runs accumulate rounding
# differently on the two backends, so their bounds are wider.
TOLERANCE = {
    "float32": {"output": (1e-3, 1e-4), "loss": (1e-3, 1e-4), "gradient": 0.01, "update": 0.05, "component": 0.01},
    "bfloat16": {"output": (5e-2, 1e-2), "loss": (2e-2, 1e-3), "gradient": 0.05, "update": 0.5, "component": 0.05},
}


# Host fallbacks that every adapter shares and that carry no model activations: device
# transfers, the argmax that locates the assayed span, the xlogy of the count loss and
# the scalar bias-correction powers inside AdamW
ALLOWED_FALLBACKS = {"aten::_to_copy", "aten::argmax.out", "aten::xlogy.OutTensor", "aten::pow.Scalar_out"}


# Relative size of the weight perturbation that stands in for rounding differences
# between two correct backends: a few float32 units in the last place, and one
# bfloat16 rounding step
FLOOR_PERTURBATION = {"float32": 1e-6, "bfloat16": 2.0 ** -9}

# A device gradient may differ from the host by this multiple of the host's noise floor
FLOOR_FACTOR = 2.0


# Bump when `measure` changes, so saved host references from the old protocol are not reused.
# 3: blocks are chosen under the backbone only, blocks never called are reported as skipped,
# block results get a host noise floor, and FP8 layer statistics are compared
PROTOCOL = 3


def reference_key(spec: dict, micro: int) -> str:
    """ Identify a host reference by the code, data, run and rows that produced it """

    import reporter

    root = Path(reporter.__file__).resolve().parent
    digest = hashlib.sha256()

    for path in sorted(root.rglob("*.py")):
        # This script only orchestrates; PROTOCOL covers the part of it that matters
        if path != Path(__file__).resolve():
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())

    return f"{PROTOCOL}:{digest.hexdigest()}:{spec['dataset_id']}:{spec['run_id']}:{micro}"


def cpu_tree(value):
    """ Copy a nested structure of tensors to host memory """

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()

    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)

    return value


def float_outputs(result: dict) -> dict:
    """ Return the model's floating-point outputs other than the loss, on the host """

    return {name: value.detach().float().cpu() for name, value in result.items()
        if isinstance(value, torch.Tensor) and value.is_floating_point() and name != "loss"}


def stack_candidates(model) -> list:
    """ The backbone's module lists and sequences of two or more blocks, with their names """

    # The stack is the backbone's: a small backbone's head can hold more weights than any of
    # its stacks, and the head is replayed whole
    root = "backbone." if isinstance(getattr(model, "backbone", None), torch.nn.Module) else ""

    return [(name, module) for name, module in model.named_modules() if name.startswith(root)
        and isinstance(module, (torch.nn.ModuleList, torch.nn.Sequential)) and len(module) >= 2]


def watch_calls(model) -> tuple[set, list]:
    """ Note which blocks of the candidate stacks the next forward pass calls """

    called, handle_list = set(), []

    for name, stack in stack_candidates(model):
        for index, child in enumerate(stack):
            handle_list.append(child.register_forward_pre_hook(
                lambda _module, _args, key=f"{name}.{index}": called.add(key)))

    return called, handle_list


def component_modules(model, called: set | None = None) -> dict:
    """
    Name the modules replayed one at a time: each block of the backbone's main stack, and the head

    The main stack is the one holding the most trainable weights, then the most weights, among
    those whose every block the forward pass calls (`called`, from `watch_calls`). NTv3's convolution tower, for one,
    calls the parts of each block rather than the block, so its blocks cannot be replayed.
    """

    stack_name, stack, size = None, None, (0, 0)

    for name, module in stack_candidates(model):
        if called is None or all(f"{name}.{index}" in called for index in range(len(module))):
            # Trainable weights first, so a LoRA run replays the blocks that hold its adapters.
            # Buffers count in the total: a quantized model holds its frozen weights as buffers
            count = (sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad),
                sum(tensor.numel() for tensor in (*module.parameters(), *module.buffers())))

            if count > size:
                stack_name, stack, size = name, module, count

    selected = {} if stack is None else {f"{stack_name}.{index}": child for index, child in enumerate(stack)}
    head = getattr(model, "head", None)

    if isinstance(head, torch.nn.Module):
        selected["head"] = head

    return selected


def float_tensors(value) -> list:
    """ List the floating-point tensors in a nested output, in a fixed order """

    if isinstance(value, torch.Tensor):
        return [value] if value.is_floating_point() else []

    if isinstance(value, dict):
        return [tensor for item in value.values() for tensor in float_tensors(item)]

    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in float_tensors(item)]

    return []


def capture_components(model, called: set | None = None) -> tuple[dict, list]:
    """ Record the first call of each component during the next forward and backward pass """

    captured, handle_list = {}, []

    for name, module in component_modules(model, called).items():
        def before(_module, args, kwargs, name=name):
            if name not in captured:
                captured[name] = {"args": cpu_tree(args), "kwargs": cpu_tree(kwargs), "grads": {}}

        def after(_module, _args, _kwargs, output, name=name):
            record = captured[name]

            if "outputs" in record:
                return

            record["outputs"] = len(float_tensors(output))

            for index, tensor in enumerate(float_tensors(output)):
                if tensor.requires_grad:
                    tensor.register_hook(lambda gradient, index=index, record=record:
                        record["grads"].setdefault(index, gradient.detach().cpu().clone()))

        handle_list.append(module.register_forward_pre_hook(before, with_kwargs=True))
        handle_list.append(module.register_forward_hook(after, with_kwargs=True))

    return captured, handle_list


def replay_components(model, spec: dict, device: str, captured: dict, selected=()) -> tuple[dict, dict]:
    """
    Run each component alone on the host's recorded input and incoming gradient

    End-to-end bfloat16 gradients differ between any two backends, because rounding
    accumulates over the depth of the model and flips ReLU gates. One block at a time,
    from identical inputs, there is nothing to accumulate, so a wrong kernel shows.
    """

    import reporter.experiments.engine as engine

    def place(value, leaf_list: list):
        if isinstance(value, torch.Tensor):
            # Detach first: a saved input that already requires a gradient would otherwise
            # arrive on the device as a non-leaf tensor and keep no gradient
            tensor = value.detach().to(device)

            if tensor.is_floating_point():
                tensor.requires_grad_(True)
                leaf_list.append(tensor)

            return tensor

        if isinstance(value, dict):
            return {key: place(item, leaf_list) for key, item in value.items()}

        if isinstance(value, (list, tuple)):
            return type(value)(place(item, leaf_list) for item in value)

        return value

    replayed, skipped, module_dict = {}, {}, dict(model.named_modules())

    for name in selected:
        if name not in captured:
            # A selected block the forward pass never called would otherwise vanish from the report
            skipped[name] = "not called by the forward pass"

    for name, record in captured.items():
        module, leaf_list = module_dict[name], []
        model.zero_grad(set_to_none=True)
        args, kwargs = place(record["args"], leaf_list), place(record["kwargs"], leaf_list)

        with engine._autocast(spec, device):
            output_list = float_tensors(module(*args, **kwargs))

        pair_list = [(output_list[index], gradient) for index, gradient in sorted(record["grads"].items())
            if output_list[index].requires_grad]
        name_list = [key for key, parameter in module.named_parameters() if parameter.requires_grad]
        target_list = leaf_list + [module.get_parameter(key) for key in name_list]
        gradient_list = [None] * len(target_list)

        if pair_list and target_list:
            # Ask only for the component's own inputs and weights, so the pass never walks into
            # a graph that the rest of the model built and has already released
            try:
                gradient_list = torch.autograd.grad([output for output, _ in pair_list], target_list,
                    [gradient.to(device=device, dtype=output.dtype) for output, gradient in pair_list],
                    allow_unused=True)

            except RuntimeError as error:
                if device != "cpu" or "backward through the graph a second time" not in str(error):
                    raise

                # The component reads state that the full forward pass left behind (an argument
                # object holding graph tensors), so it cannot run alone. The host decides which
                # components are replayed; the device then replays exactly those.
                skipped[name] = "reads graph state from the full forward pass"
                continue

        if device == "neuron":
            import torch_neuronx

            torch_neuronx.synchronize()

        def host(tensor):
            return None if tensor is None else tensor.detach().float().cpu()

        replayed[name] = {"outputs": [host(output) for output in output_list],
            "parameter_gradients": {key: host(gradient) for key, gradient
                in zip(name_list, gradient_list[len(leaf_list):]) if gradient is not None},
            "input_gradients": [host(gradient) for gradient in gradient_list[:len(leaf_list)]]}
        del args, kwargs, output_list, pair_list, leaf_list, target_list, gradient_list

    model.zero_grad(set_to_none=True)

    return replayed, skipped


def measure(model, spec: dict, device: str, training: dict, validation: dict, micro: int,
        captured: dict | None = None) -> dict:
    """ Run the parity protocol on one device and return every compared quantity """

    import reporter.experiments.engine as engine
    from reporter.experiments.protocols import model_state

    def synchronize() -> None:
        if device == "neuron":
            import torch_neuronx

            torch_neuronx.synchronize()

    def rows(batch: dict, low: int, high: int) -> dict:
        return {name: value[low:high].to(device) for name, value in batch.items()}

    protocol, recipe = spec["protocol"]["name"], spec["training"]
    measured = {"initial": cpu_tree(model_state(model, protocol)), "seconds": {}}

    # Evaluation mode switches dropout off, so the two devices compute the same function
    model.eval()
    start = time.monotonic()

    called, watch_list = watch_calls(model) if captured is None else (None, [])

    with torch.no_grad(), engine._autocast(spec, device):
        measured["validation"] = float_outputs(model(**rows(validation, 0, micro)))

    for handle in watch_list:
        handle.remove()

    synchronize()
    measured["seconds"]["validation_forward"] = time.monotonic() - start
    model.zero_grad(set_to_none=True)
    start = time.monotonic()
    handle_list = []

    if captured is None:
        # Host: record what each component saw in this pass, for the replay on both backends
        captured, handle_list = capture_components(model, called)
        measured["component_selection"] = sorted(component_modules(model, called))

    with engine._autocast(spec, device):
        result = model(**rows(training, 0, micro))

    result["loss"].backward()
    synchronize()

    for handle in handle_list:
        handle.remove()

    if handle_list:
        # A component whose forward pass did not return (an early exit at the read-out) cannot be replayed
        captured = {name: record for name, record in captured.items() if "outputs" in record}
    measured["seconds"]["forward_backward"] = time.monotonic() - start
    measured["loss"] = result["loss"].detach().float().cpu()
    measured["outputs"] = float_outputs(result)
    missing_list = [name for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None]

    if missing_list:
        raise AssertionError(f"Trainable tensors without a gradient: {missing_list[:5]}")

    measured["gradients"] = {name: parameter.grad.detach().float().cpu()
        for name, parameter in model.named_parameters() if parameter.requires_grad}
    del result
    start = time.monotonic()
    measured["captured"] = captured
    measured["components"], measured["components_skipped"] = replay_components(model, spec, device, captured,
        measured.get("component_selection", ()))
    measured["seconds"]["component_replay"] = time.monotonic() - start

    parameter_list = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameter_list, lr=recipe["lr"], weight_decay=recipe["weight_decay"],
        betas=(recipe["adam_beta1"], recipe["adam_beta2"]), eps=recipe["adam_epsilon"])
    measured["update_losses"] = []
    start = time.monotonic()

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0

        for low in (0, micro):
            with engine._autocast(spec, device):
                loss = model(**rows(training, low, low + micro))["loss"] / 2

            loss.backward()
            total += float(loss.detach().float().cpu())

        torch.nn.utils.clip_grad_norm_(parameter_list, recipe["max_grad_norm"], error_if_nonfinite=True,
            foreach=False)
        optimizer.step()
        synchronize()
        measured["update_losses"].append(total)

    measured["seconds"]["three_updates"] = time.monotonic() - start
    measured["updated"] = cpu_tree(model_state(model, protocol))

    return measured


def gradient_floor(model, spec: dict, training: dict, micro: int, expected: dict, draws: int) -> dict:
    """
    Measure how far rounding-sized weight changes move each gradient on the host

    A gradient can be ill-conditioned: one ReLU unit that sits at zero, or a long chain
    of bfloat16 products, turns a last-place difference into a visible one. Two correct
    backends then disagree by more than any fixed bound. Each draw scales every weight
    by `1 + FLOOR_PERTURBATION * normal`, recomputes the gradients on the host and
    records their relative L2 distance from the unperturbed ones. The floor of a tensor
    is the largest distance over the draws.
    """

    import reporter.experiments.engine as engine

    scale = FLOOR_PERTURBATION[spec["execution"].get("arithmetic", spec["execution"]["precision"])]
    generator = torch.Generator().manual_seed(spec["seed"] + 1)
    weight_list = [parameter for parameter in model.parameters() if parameter.is_floating_point()]
    saved_list = [parameter.detach().clone() for parameter in weight_list]
    batch = {name: value[:micro] for name, value in training.items()}
    floor = {name: 0.0 for name in expected}
    model.eval()

    for _ in range(draws):
        with torch.no_grad():
            for parameter, saved in zip(weight_list, saved_list):
                noise = torch.randn(saved.shape, generator=generator, dtype=torch.float32)
                parameter.copy_(saved * (1 + scale * noise.to(saved.dtype)))

        model.zero_grad(set_to_none=True)

        with engine._autocast(spec, "cpu"):
            loss = model(**batch)["loss"]

        loss.backward()

        for name, parameter in model.named_parameters():
            if name in expected:
                error = parameter.grad.detach().float() - expected[name]
                floor[name] = max(floor[name], float(error.norm() / expected[name].norm().clamp_min(1e-10)))

    with torch.no_grad():
        for parameter, saved in zip(weight_list, saved_list):
            parameter.copy_(saved)

    model.zero_grad(set_to_none=True)

    return floor


def component_floor(model, spec: dict, captured: dict, expected: dict, draws: int) -> dict:
    """
    Measure how far rounding-sized weight changes move each replayed block on the host

    The block-replay counterpart of `gradient_floor`: the same perturbation, then every block
    replayed again from the same recorded inputs. A block that amplifies rounding (Evo 2-1B's
    first block adds a mixer output to the embedding it nearly cancels) shows a large floor;
    an ordinary block shows one near zero, and the fixed bound decides.
    """

    scale = FLOOR_PERTURBATION[spec["execution"].get("arithmetic", spec["execution"]["precision"])]
    generator = torch.Generator().manual_seed(spec["seed"] + 2)
    weight_list = [parameter for parameter in model.parameters() if parameter.is_floating_point()]
    saved_list = [parameter.detach().clone() for parameter in weight_list]
    floor: dict = {}

    def note(component, kind, actual, value):
        if actual is None or value is None:
            return

        relative = float((actual - value).norm() / value.norm().clamp_min(1e-12))
        floor[f"{component}|{kind}"] = max(floor.get(f"{component}|{kind}", 0.0), relative)

    for _ in range(draws):
        with torch.no_grad():
            for parameter, saved in zip(weight_list, saved_list):
                noise = torch.randn(saved.shape, generator=generator, dtype=torch.float32)
                parameter.copy_(saved * (1 + scale * noise.to(saved.dtype)))

        replayed, _ = replay_components(model, spec, "cpu", captured)

        for component, value in expected.items():
            actual = replayed.get(component)

            if actual is None:
                continue

            for index, item in enumerate(value["outputs"]):
                note(component, f"output {index}", actual["outputs"][index], item)

            for key, item in value["parameter_gradients"].items():
                note(component, f"gradient of {key}", actual["parameter_gradients"].get(key), item)

            for index, item in enumerate(value["input_gradients"]):
                note(component, f"input gradient {index}", actual["input_gradients"][index], item)

    with torch.no_grad():
        for parameter, saved in zip(weight_list, saved_list):
            parameter.copy_(saved)

    model.zero_grad(set_to_none=True)

    return floor


def compare(reference: dict, device: dict, tolerance: dict) -> tuple[dict, list[str]]:
    """ Compare the device measurements with the host reference; return the checks and the failures """

    checks, failure_list = {}, []

    def close(actual, expected, bounds) -> bool:
        return bool(torch.isclose(actual, expected, rtol=bounds[0], atol=bounds[1]).all())

    for group in ("validation", "outputs"):
        for name, expected in reference[group].items():
            actual = device[group][name]
            checks[f"{group}.{name}.max_abs"] = float((actual - expected).abs().max())

            if not close(actual, expected, tolerance["output"]):
                failure_list.append(f"{group} {name} differs by up to {checks[f'{group}.{name}.max_abs']:.4g}")

    checks["loss"] = [float(reference["loss"]), float(device["loss"])]

    if not close(device["loss"], reference["loss"], tolerance["loss"]):
        failure_list.append(f"loss differs: host {checks['loss'][0]:.6g}, device {checks['loss'][1]:.6g}")

    component_list = []

    def component_check(component: str, kind: str, actual, expected) -> None:
        if actual is None or expected is None:
            if (actual is None) != (expected is None):
                failure_list.append(f"component {component} {kind} exists on one backend only")

            return

        error = actual - expected
        relative = float(error.norm() / expected.norm().clamp_min(1e-12))
        maximum = float(error.abs().max())
        host_floor = reference.get("component_floor", {}).get(f"{component}|{kind}")
        bound = max(tolerance["component"], FLOOR_FACTOR * (host_floor or 0.0))
        component_list.append({"component": component, "kind": kind, "relative_l2": relative, "max_abs": maximum,
            "host_floor": host_floor, "bound": bound})

        if not (relative < bound or maximum < 1e-5):
            failure_list.append(f"component {component} {kind} differs: relative L2 {relative:.4g} "
                f"(bound {bound:.4g}), max {maximum:.4g}")

    for component, expected in reference["components"].items():
        actual = device["components"][component]

        for index, value in enumerate(expected["outputs"]):
            component_check(component, f"output {index}", actual["outputs"][index], value)

        for key, value in expected["parameter_gradients"].items():
            component_check(component, f"gradient of {key}", actual["parameter_gradients"].get(key), value)

        for index, value in enumerate(expected["input_gradients"]):
            component_check(component, f"input gradient {index}", actual["input_gradients"][index], value)

    checks["components"] = component_list
    checks["components_replayed"] = len(reference["components"])
    checks["components_skipped"] = reference.get("components_skipped", {})
    checks["component_worst_relative_l2"] = max([item["relative_l2"] for item in component_list
        if item["max_abs"] >= 1e-5], default=0.0)
    checks["component_host_floor_worst"] = max(reference.get("component_floor", {}).values(), default=None)
    # Block results that pass only because the host block itself is that sensitive to rounding
    checks["components_admitted_by_floor"] = [f"{item['component']} {item['kind']}" for item in component_list
        if item["max_abs"] >= 1e-5 and tolerance["component"] <= item["relative_l2"] < item["bound"]]

    gradient_list, floor = [], reference.get("gradient_floor", {})

    for name, expected in reference["gradients"].items():
        error = device["gradients"][name] - expected
        relative = float(error.norm() / expected.norm().clamp_min(1e-10))
        maximum = float(error.abs().max())
        bound = max(tolerance["gradient"], FLOOR_FACTOR * floor.get(name, 0.0))
        gradient_list.append({"name": name, "relative_l2": relative, "max_abs": maximum,
            "reference_norm": float(expected.norm()), "host_floor": floor.get(name), "bound": bound})

        if not (relative < bound or maximum < 1e-5):
            failure_list.append(f"gradient of {name} differs: relative L2 {relative:.4g} "
                f"(bound {bound:.4g}), max {maximum:.4g}")

    checks["gradients"] = gradient_list
    checks["gradient_host_floor_worst"] = max(floor.values(), default=None)
    # Tensors that pass only because the host itself is that sensitive to rounding
    checks["gradients_admitted_by_floor"] = [item["name"] for item in gradient_list
        if item["max_abs"] >= 1e-5 and tolerance["gradient"] <= item["relative_l2"] < item["bound"]]
    checks["gradient_worst_relative_l2"] = max([item["relative_l2"] for item in gradient_list
        if item["max_abs"] >= 1e-5], default=0.0)

    # Three AdamW updates: compare the change in the weights, not the weights, so the
    # frozen bulk of each tensor cannot hide a wrong update
    error_square, change_square = 0.0, 0.0

    # A buffer that a module registers during its first forward pass (a rotary cache) is in the
    # state after the updates and not before; it is not a weight, so it is listed and left out
    checks["update_names_registered_late"] = [name for name in reference["updated"]
        if name not in reference["initial"] or name not in device["updated"]]

    if any(name.endswith((".weight", ".bias")) for name in checks["update_names_registered_late"]):
        failure_list.append(f"weights missing from a saved state: {checks['update_names_registered_late'][:4]}")

    # Statistics a layer keeps beside its weights (FP8 scales and histories) are records, not
    # tensors: compared entry by entry, relative to the largest entry of each. Forward records
    # are maxima of inputs and weights and get the output bound. Backward records are maxima
    # of gradients, so a device gradient off by a relative e moves them by about e: they get
    # twice the worst end-to-end gradient error measured above, or the fixed gradient bound
    gradient_bound = max(tolerance["gradient"], FLOOR_FACTOR * max([item["relative_l2"]
        for item in gradient_list if item["max_abs"] >= 1e-5], default=0.0))
    state_gap = {"forward": 0.0, "backward": 0.0}
    state_worst = {"forward": None, "backward": None}

    for name, expected in reference["updated"].items():
        if isinstance(expected, dict):
            for key, value in expected.items():
                direction = "backward" if key.endswith("bwd") else "forward"
                other = device["updated"][name][key].double()
                gap = float((other - value.double()).abs().max() / value.double().abs().max().clamp_min(1e-30))

                if gap > state_gap[direction]:
                    state_gap[direction], state_worst[direction] = gap, f"{name}.{key}"

    checks["extra_state_relative_gap"] = state_gap
    checks["extra_state_worst_entry"] = state_worst
    checks["extra_state_bounds"] = {"forward": tolerance["output"][0], "backward": gradient_bound}

    for direction, bound in checks["extra_state_bounds"].items():
        if state_gap[direction] >= bound:
            failure_list.append(f"{direction} layer statistics after three updates differ by up to "
                f"{state_gap[direction]:.3g} of their largest entry (bound {bound:.3g}, {state_worst[direction]})")

    for name, expected in reference["updated"].items():
        if isinstance(expected, dict) or not expected.is_floating_point() or name in checks["update_names_registered_late"]:
            continue

        initial = reference["initial"][name].double()
        error_square += float((device["updated"][name].double() - expected.double()).square().sum())
        change_square += float((expected.double() - initial).square().sum())

    checks["update_relative_l2"] = (error_square / max(change_square, 1e-300)) ** 0.5
    checks["update_losses"] = [reference["update_losses"], device["update_losses"]]

    if change_square == 0.0:
        failure_list.append("three updates did not change any weight on the host")

    elif checks["update_relative_l2"] >= tolerance["update"]:
        failure_list.append(f"weights after three updates differ: relative L2 of the change "
            f"{checks['update_relative_l2']:.4g}")

    return checks, failure_list


def train_mode_checks(model, spec: dict, training: dict, micro: int) -> dict:
    """ Overfit a tiny set in training mode on the device, then check exact resume """

    import torch_neuronx

    import reporter.experiments.engine as engine
    from reporter.experiments.protocols import model_state, restore_model

    protocol, recipe = spec["protocol"]["name"], spec["training"]
    parameter_list = [parameter for parameter in model.parameters() if parameter.requires_grad]
    first = {name: value[:micro].to("neuron") for name, value in training.items()}

    def new_optimizer():
        return torch.optim.AdamW(parameter_list, lr=recipe["lr"], weight_decay=recipe["weight_decay"],
            betas=(recipe["adam_beta1"], recipe["adam_beta2"]), eps=recipe["adam_epsilon"])

    optimizer = new_optimizer()

    def update() -> float:
        optimizer.zero_grad(set_to_none=True)

        with engine._autocast(spec, "neuron"):
            loss = model(**first)["loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameter_list, recipe["max_grad_norm"], error_if_nonfinite=True,
            foreach=False)
        optimizer.step()
        torch_neuronx.synchronize()

        return float(loss.detach().float().cpu())

    model.train()
    start = time.monotonic()
    loss_list = [update() for _ in range(8)]
    seconds = (time.monotonic() - start) / 8

    # A few rows at the full learning rate can overshoot from one update to the next, so
    # ask for a loss below the starting one at some update, not at the last
    if not min(loss_list[1:]) < loss_list[0]:
        raise AssertionError(f"Eight updates on {micro} rows never lowered the loss: {loss_list}")

    checkpoint = {"model": cpu_tree(model_state(model, protocol)), "optimizer": cpu_tree(optimizer.state_dict()),
        "rng": cpu_tree(engine._rng_state())}
    expected_loss = update()
    expected = cpu_tree(model_state(model, protocol))

    restore_model(model, checkpoint["model"], protocol)
    optimizer = new_optimizer()
    optimizer.load_state_dict(checkpoint["optimizer"])
    engine._restore_rng(checkpoint["rng"])
    resumed_loss = update()
    actual = cpu_tree(model_state(model, protocol))

    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=1e-5, atol=1e-6,
            msg=lambda text, name=name: f"{name}: {text}")

    return {"tiny_set_losses": loss_list, "seconds_per_update": seconds, "expected_loss": expected_loss,
        "resumed_loss": resumed_loss, "resume_matched": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", type=Path, default=Path("configs"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--rows", type=int, default=4, help="Rows per forward pass (at most the run's batch size)")
    parser.add_argument("--threads", type=int, default=8, help="Host threads for the reference")
    parser.add_argument("--floor-draws", type=int, default=4,
        help="Host draws for the gradient noise floor; 0 keeps the fixed gradient bound only")
    parser.add_argument("--host-only", action="store_true", help="Stop after the host reference; touches no device")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    import reporter.experiments.engine as engine
    from reporter.config import use_config
    from reporter.experiments.protocols import restore_model
    from reporter.run import run_pair
    from reporter.trainium import SUPPORT, require_native_stack, session

    if not args.host_only:
        # Autograd sizes its device queues at the first backward pass, so the Neuron
        # backend has to be loaded before the host reference runs one
        require_native_stack()

    torch.set_num_threads(args.threads)
    spec = run_pair(args.task, args.model, configs=args.configs, data_root=args.data_root,
        output=args.output / "runs", device="neuron", dry_run=True)["resolved"]
    alias, precision = spec["backbone"], spec["execution"]["precision"]

    if alias == "species_specific_mlm_baseline":
        # The shared alias stands for the task's own species model, which is what the adapter knows
        alias = spec["settings"]["studies"][args.task]["species_specific_mlm_backbone"]

    # The coarsest arithmetic in the model sets the tolerances: a float32 model whose frozen
    # linears compute in bfloat16 (NF4) reproduces only to bfloat16 rounding on any backend
    arithmetic = SUPPORT.get(alias, {}).get("arithmetic", precision)
    spec["execution"]["arithmetic"] = arithmetic
    micro = min(args.rows, spec["training"]["batch_size"])
    report = {"status": "running", "protocol": PROTOCOL, "task": args.task, "model": alias, "precision": precision,
        "dataset_id": spec["dataset_id"], "code_id": spec["code_id"], "rows_per_forward": micro,
        "arithmetic": arithmetic, "tolerance": TOLERANCE[arithmetic], "phase": "host_reference"}

    def save() -> None:
        temporary = args.output / "result.json.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output / "result.json")
        print(report["status"], report["phase"], flush=True)

    def with_device(device: str) -> dict:
        resolved = copy.deepcopy(spec)
        resolved["execution"]["device"] = device

        return resolved

    save()

    try:
        saved_path = args.output / "host_reference.pt"
        saved = torch.load(saved_path, map_location="cpu", weights_only=False) if saved_path.exists() else None

        key = reference_key(spec, micro)

        if saved is not None and saved.get("key") == key:
            # Same code, data and rows: the host reference from an earlier attempt still holds
            reference, training, validation = saved["reference"], saved["training"], saved["validation"]
            index_list = saved["training_indices"]
            report["host_reference_reused"] = True

        else:
            with use_config(spec["settings"]), session(alias, device="cpu"):
                model, _, collate, dataset, _, _ = engine.build(with_device("cpu"))
                training_rows = dataset("training")
                generator = torch.Generator().manual_seed(spec["seed"])
                index_list = torch.multinomial(training_rows.weights, 2 * micro, replacement=True,
                    generator=generator).tolist()
                training = collate([training_rows[index] for index in index_list])
                validation_rows = dataset("validation")
                validation = collate([validation_rows[index] for index in range(micro)])
                reference = measure(model, with_device("cpu"), "cpu", training, validation, micro)
                del model

            torch.save({"reference": reference, "training": training, "validation": validation,
                "training_indices": index_list, "key": key}, saved_path)

        floor_path = args.output / "host_floor.pt"
        floor_key = f"{key}:{args.floor_draws}:components"
        saved = torch.load(floor_path, map_location="cpu", weights_only=False) if floor_path.exists() else None

        if args.floor_draws and (saved is None or saved.get("key") != floor_key):
            with use_config(spec["settings"]), session(alias, device="cpu"):
                model, *_ = engine.build(with_device("cpu"))
                restore_model(model, reference["initial"], spec["protocol"]["name"])
                saved = {"key": floor_key, "floor": gradient_floor(model, with_device("cpu"), training, micro,
                    reference["gradients"], args.floor_draws)}
                # gradient_floor puts every weight back exactly
                saved["component_floor"] = component_floor(model, with_device("cpu"),
                    {name: record for name, record in reference["captured"].items() if name in reference["components"]},
                    reference["components"], args.floor_draws)
                del model

            torch.save(saved, floor_path)

        reference["gradient_floor"] = saved["floor"] if args.floor_draws else {}
        reference["component_floor"] = saved.get("component_floor", {}) if args.floor_draws else {}
        report["gradient_floor"] = {"draws": args.floor_draws, "perturbation": FLOOR_PERTURBATION[arithmetic],
            "factor": FLOOR_FACTOR}
        report.update(training_indices=index_list, host_seconds=reference["seconds"],
            input_shapes={name: list(value.shape) for name, value in training.items()},
            trainable_tensors=len(reference["gradients"]), phase="device")
        save()

        if args.host_only:
            report["status"], report["phase"] = "host_reference_ready", "host_reference"
            return

        with use_config(spec["settings"]), session(alias) as versions:
            import torch_neuronx

            report["versions"] = versions
            model, *_ = engine.build(with_device("neuron"))
            restore_model(model, reference["initial"], spec["protocol"]["name"])
            device = measure(model, with_device("neuron"), "neuron", training, validation, micro,
                captured={name: record for name, record in reference["captured"].items()
                    if name in reference["components"]})
            report["device_seconds"] = device["seconds"]
            report["parity_fallback_ops"] = sorted(set(torch_neuronx.get_fallback_ops()))
            report["phase"] = "parity"
            save()
            report["parity"], failure_list = compare(reference, device, TOLERANCE[arithmetic])

            if failure_list:
                report["parity_failures"] = failure_list
                raise AssertionError(f"Device differs from the host in {len(failure_list)} checks; first: "
                    f"{failure_list[0]}")

            report["phase"] = "training_mode"
            save()
            report["training_mode"] = train_mode_checks(model, with_device("neuron"), training, micro)
            report["fallback_ops"] = sorted(set(torch_neuronx.get_fallback_ops()))
            unexpected_list = sorted(set(report["fallback_ops"]) - ALLOWED_FALLBACKS)

            if unexpected_list:
                raise AssertionError(f"Operations fell back to the host CPU: {unexpected_list}")

        report["status"], report["phase"] = "passed", "complete"

    except Exception as error:
        report.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise

    finally:
        save()


if __name__ == "__main__":
    main()
