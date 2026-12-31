"""Bounded, depth-first optical transport in an ordered stack."""

from dataclasses import dataclass

import torch

from .coating import interact
from .sensor import pixel_indices


@dataclass
class Packet:
    """Histories in the same medium with the same reflection sequence."""

    o: torch.Tensor
    d: torch.Tensor
    power: torch.Tensor
    slot: torch.Tensor
    region: int
    reflections: tuple
    depth: int
    opl: torch.Tensor | None = None


def _nearest(stack, packet, loss):
    """Choose the nearer exit from either boundary of the incident region."""
    region = packet.region
    right = stack.hit(region, packet.o, packet.d, 1)
    left = stack.hit(region - 1, packet.o, packet.d, -1) if region else None
    to_right = torch.ones_like(right.clear) if left is None else right.t <= left.t
    distance = right.t if left is None else torch.minimum(left.t, right.t)
    missed = ~torch.isfinite(distance)
    failed = right.failed & (to_right | ~torch.isfinite(right.t))
    if left is not None:
        failed |= left.failed & (~to_right | ~torch.isfinite(left.t))
    # A failed refinement has no reliable distance. Do not jump past it.
    loss["unresolved"] += packet.power[failed].sum()
    missing = missed & ~failed
    if region == 0 and packet.depth:
        loss["escaped"] += packet.power[missing].sum()
    else:
        loss["blocked"] += packet.power[missing].sum()
    live = ~(missed | failed)
    for i, hit, select, side in (
        (region, right, to_right, 1),
        (region - 1, left, ~to_right, -1),
    ):
        if hit is None:
            continue
        chosen = live & select
        loss["blocked"] += packet.power[chosen & ~hit.clear].sum()
        keep = chosen & hit.clear
        index = torch.nonzero(keep, as_tuple=True)[0]
        if index.numel():
            yield i, side, hit, index


def _branches(power, r, t, random):
    """Yield reflection and transmission weights, or one importance-weighted branch."""
    if random is None:
        return power * r, power * t
    surviving = r + t
    reflected = random * surviving < r
    total = power * surviving
    return torch.where(reflected, total, 0.0), torch.where(reflected, 0.0, total)


def propagate(
    stack, packet, coatings, sensor, budget, collector, *, history_start=0, target=None
):
    """Trace one bounded chunk. A target selects one prescribed diagnostic path."""
    todo = [packet]
    loss = collector.loss
    while todo:
        collector.peak_packets = max(collector.peak_packets, len(todo))
        current = todo.pop()
        if current.depth >= budget.max_interactions:
            loss["truncated"] += current.power.sum()
            continue
        for i, side, hit, k in _nearest(stack, current, loss):
            collector.interactions += k.numel()
            d = current.d[k]
            power = current.power[k]
            slot = current.slot[k]
            path = current.reflections
            o = current.o[k] + hit.t[k, None] * d
            n = stack.indices[current.region]
            opl = None if current.opl is None else current.opl[k] + n * hit.t[k]

            if i == stack.sensor_id:
                if target is not None:
                    if path == target:
                        collector.record(slot, o, d, power, opl)
                    continue
                inside, pixels = pixel_indices(collector.lens, o)
                loss["detector_miss"] += power[~inside].sum()
                slot, o, d, power = slot[inside], o[inside], d[inside], power[inside]
                if not power.numel():
                    continue
                coating = sensor
                reflection = d.clone()
                reflection[:, 2].neg_()
                r = torch.full_like(power, sensor.reflectance)
                t = torch.full_like(
                    power, 1.0 - (sensor.reflectance + sensor.absorption)
                )
                label = "sensor"
            else:
                coating = coatings[i]
                label = i
                reflection, transmission, r, t = interact(
                    d, hit.normal[k], n, stack.indices[current.region + side], coating
                )
            loss["absorbed"] += power.sum() * coating.absorption
            random = None
            if collector.sampler is not None and coating.reflectance not in (0.0, 1.0):
                # Slots survive compaction and branch reordering within the packet.
                random = collector.sampler.draw(history_start + slot, current.depth)
            pr, pt = _branches(power, r, t, random)
            if target is not None:
                if len(path) < len(target) and label == target[len(path)]:
                    pt.zero_()
                else:
                    pr.zero_()
            if len(path) >= budget.max_reflections:
                loss["truncated"] += pr.sum()
            else:
                mask = pr > 0
                if mask.any():
                    todo.append(
                        Packet(
                            o[mask],
                            reflection[mask],
                            pr[mask],
                            slot[mask],
                            current.region,
                            path + (label,),
                            current.depth + 1,
                            None if opl is None else opl[mask],
                        )
                    )
            mask = pt > 0
            if mask.any():
                if i == stack.sensor_id:
                    collector.detect(path, pixels[inside][mask], pt[mask], slot[mask])
                else:
                    todo.append(
                        Packet(
                            o[mask],
                            transmission[mask],
                            pt[mask],
                            slot[mask],
                            current.region + side,
                            path,
                            current.depth + 1,
                            None if opl is None else opl[mask],
                        )
                    )
