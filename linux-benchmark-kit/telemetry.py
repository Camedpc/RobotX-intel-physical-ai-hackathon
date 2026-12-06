"""Discover and read Linux sysfs telemetry without assuming sensor scope."""

import math
import re
from dataclasses import dataclass
from pathlib import Path


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


@dataclass(frozen=True)
class Sensor:
    path: Path
    kind: str
    scope: str
    label: str
    scale: float
    wrap: float | None = None
    battery: Path | None = None

    def sample(self):
        value = read(self.path)
        if value is None:
            return None
        try:
            number = float(value) * self.scale
            if self.battery:
                if read(self.battery / "status") != "Discharging":
                    return None
                if self.path.name == "current_now":
                    voltage = read(self.battery / "voltage_now")
                    if voltage is None:
                        return None
                    number = abs(number) * float(voltage) * 1e-6
                if number <= 0:
                    return None
            return number if math.isfinite(number) else None
        except ValueError:
            return None

    def describe(self):
        return dict(path=str(self.path), kind=self.kind, scope=self.scope, label=self.label,
                    unit={"energy": "J", "power": "W", "temperature": "degC"}[self.kind],
                    wrap_j=self.wrap, readable_at_start=self.sample() is not None)


def discover(wall_meter=None, root=Path("/sys")):
    sensors = []
    powercap = root / "class/powercap"
    zones = {zone.resolve(): zone for zone in powercap.glob("intel-rapl*") if zone.is_dir()}
    for zone in list(zones.values()):
        for child in zone.glob("intel-rapl*"):
            zones.setdefault(child.resolve(), child)
    for zone in sorted(zones.values()):
        counter = zone / "energy_uj"
        if not counter.exists():
            continue
        maximum = read(zone / "max_energy_range_uj")
        wrap = int(maximum) * 1e-6 if maximum and maximum.isdigit() else None
        sensors.append(Sensor(counter, "energy", "rapl_domain", read(zone / "name") or zone.name, 1e-6, wrap))

    for chip in sorted((root / "class/hwmon").glob("hwmon*")):
        name = read(chip / "name") or chip.name
        hardware = (chip / "device").resolve()
        for path in sorted(chip.iterdir()):
            match = re.fullmatch(r"(temp|power|energy)(\d+)_(input|average)", path.name)
            if not match:
                continue
            prefix, channel, reading = match.groups()
            kind = {"temp": "temperature", "power": "power", "energy": "energy"}[prefix]
            label = read(chip / f"{prefix}{channel}_label") or path.name
            gpu = name in {"i915", "xe", "amdgpu", "nouveau", "nvidia"}
            scope = "gpu_hwmon" if gpu else "hwmon_domain"
            sensors.append(Sensor(path, kind, scope, f"{name} {label} ({reading}, {hardware.name})",
                                  1e-3 if kind == "temperature" else 1e-6))

    for zone in sorted((root / "class/thermal").glob("thermal_zone*")):
        if (zone / "temp").exists():
            sensors.append(Sensor(zone / "temp", "temperature", "thermal_zone",
                                  read(zone / "type") or zone.name, 1e-3))

    batteries = [entry for entry in sorted((root / "class/power_supply").glob("*"))
                 if read(entry / "type") == "Battery" and read(entry / "present") != "0"]
    for battery in batteries:
        channel = battery / "power_now"
        if not channel.exists() and (battery / "voltage_now").exists():
            channel = battery / "current_now"
        if channel.exists():
            scope = "whole_system_battery" if len(batteries) == 1 else "individual_battery"
            sensors.append(Sensor(channel, "power", scope, battery.name, 1e-6, battery=battery))
    if wall_meter:
        sensors.append(Sensor(wall_meter, "power", "whole_system_wall", "External AC meter", 1.0))
    return sensors


def summarize(sensor, readings, duration, frames):
    valid = [(offset, value) for offset, value in readings if value is not None]
    result = {"samples": len(valid)}
    if sensor.kind == "temperature":
        if valid:
            values = [value for _, value in valid]
            result.update(start_c=values[0], end_c=values[-1], max_c=max(values))
        return result
    # Avoid extrapolating incomplete sensor data or bridging gaps.
    if len(valid) < 2 or len(valid) != len(readings):
        return result
    intervals = [(t1 - t0, v0, v1) for (t0, v0), (t1, v1) in zip(valid, valid[1:])]
    if valid[0][0] > 0.25 or valid[-1][0] < duration - 0.25 or any(dt <= 0 for dt, _, _ in intervals):
        return result
    if sensor.kind == "energy":
        deltas = [(v1 - v0) if v1 >= v0 else (v1 - v0 + sensor.wrap if sensor.wrap else math.nan)
                  for _, v0, v1 in intervals]
        if any(not math.isfinite(delta) or delta < 0 for delta in deltas):
            return result
        energy = sum(deltas)
    else:
        if any(value < 0 for _, value in valid):
            return result
        energy = sum(dt * (v0 + v1) / 2 for dt, v0, v1 in intervals)
    sampled_duration = valid[-1][0] - valid[0][0]
    result.update(sampled_duration_s=sampled_duration, energy_j=energy, mean_w=energy / sampled_duration,
                  images_per_j=frames / energy if frames and energy > 0 else None)
    return result
