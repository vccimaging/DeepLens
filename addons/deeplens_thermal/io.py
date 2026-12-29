"""Passive thermal metadata exchange for Zemax ZMX and CODE V SEQ files.

The temperature of the stored prescription, the temperatures of individual
configurations and the reference state of a thermal simulation are distinct.
No vendor macro, pickup or solve runs during file exchange.
"""

import codecs
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from deeplens import GeoLens

from .environment import finite
from .thermo_optic import ThermalGlass

_MMHG_PER_ATM = 760.0
# Fixed-value tail of TEMP and PRES in the Zemax sequential text format.
_FIXED = (0, 0, 0, 1, 1, 1, 0, 0)


def _index(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}.")


def _conditions(temperature_c=None, pressure_atm=None):
    if temperature_c is not None:
        finite(temperature_c, "Temperature")
    if pressure_atm is not None and finite(pressure_atm, "Pressure") < 0:
        raise ValueError("Pressure must be nonnegative.")


@dataclass(frozen=True)
class SurfaceTCE:
    """Zemax TCED value in ppm/K, indexed by the file's SURF number."""

    surface: int
    cte_ppm_k: float

    def __post_init__(self):
        _index(self.surface, "Surface", minimum=0)
        finite(self.cte_ppm_k, "Surface CTE")


@dataclass(frozen=True)
class ThermalConfig:
    """One Zemax configuration's explicit system TEMP and PRES operands."""

    index: int
    temperature_c: float | None = None
    pressure_atm: float | None = None

    def __post_init__(self):
        _index(self.index, "Configuration")
        _conditions(self.temperature_c, self.pressure_atm)
        if self.temperature_c is None and self.pressure_atm is None:
            raise ValueError("A configuration needs a temperature or pressure.")


@dataclass(frozen=True)
class ThermalData:
    """File conditions and explicit thermal records, with missing values left unset.

    The header is the stored environment in Zemax and the reference air in
    CODE V. Pressure is expressed in atmospheres in Python. Native records
    contain coupled operands, scoped settings or solve data for inspection.
    Use the original file as the template to retain these records.
    """

    temperature_c: float | None = None
    pressure_atm: float | None = None
    adjust_index: bool | None = None
    surface_tce: tuple[SurfaceTCE, ...] = ()
    configs: tuple[ThermalConfig, ...] = ()
    config_count: int | None = None
    active_config: int | None = None
    native_records: tuple[str, ...] = ()
    file_format: str | None = None
    surface_temperature_c: float | None = None
    surface_pressure_atm: float | None = None

    def __post_init__(self):
        _conditions(self.temperature_c, self.pressure_atm)
        _conditions(self.surface_temperature_c, self.surface_pressure_atm)
        if self.adjust_index is not None and type(self.adjust_index) is not bool:
            raise ValueError("adjust_index must be a boolean.")
        if self.config_count is not None:
            _index(self.config_count, "Configuration count")
        if self.active_config is not None:
            _index(self.active_config, "Active configuration")
            if self.config_count is None or self.active_config > self.config_count:
                raise ValueError("Active configuration outside MNUM range.")
        if len({item.surface for item in self.surface_tce}) != len(self.surface_tce):
            raise ValueError("Duplicate TCED surface.")
        if len({item.index for item in self.configs}) != len(self.configs):
            raise ValueError("Duplicate configuration.")
        if self.config_count is not None and any(
            c.index > self.config_count for c in self.configs
        ):
            raise ValueError("Configuration outside MNUM range.")


def _format(path):
    suffix = Path(path).suffix.lower()
    if suffix not in (".zmx", ".seq"):
        raise ValueError("Expected a .zmx or .seq lens file.")
    return suffix[1:]


def _flag(value, yes, no):
    if value.upper() not in yes + no:
        raise ValueError(f"Invalid index adjustment flag {value!r}.")
    return value.upper() in yes


def _zemax(text):
    header, spans, rows, coefficients, native = {}, {}, {}, [], []
    surface = count = active = None
    operands = []
    coupled = False
    word = re.compile(r"\S+")
    for line in re.finditer(r"[^\r\n]+", text):
        tokens = list(word.finditer(text, *line.span()))
        if not tokens:
            continue
        key = tokens[0][0].upper()
        fields = [m[0] for m in tokens[1:]]
        # OpticStudio follows MNUM with a switched-off MOFF placeholder,
        # even in single-configuration files. It configures nothing.
        if key == "MOFF" and count is not None:
            continue
        if count is not None:
            operands.append(line[0].strip())
        if key == "ENVD":
            if header or len(fields) != 3:
                raise ValueError(
                    "Expected a single ENVD temperature, pressure and flag."
                )
            header = dict(
                temperature_c=float(fields[0]),
                pressure_atm=float(fields[1]),
                adjust_index=_flag(fields[2], ("1",), ("0",)),
            )
            spans = dict(zip(header, tokens[1:], strict=True))
        elif key == "SURF":
            if len(fields) != 1:
                raise ValueError("Invalid SURF number.")
            surface = int(fields[0])
        elif key == "TCED":
            if surface is None or not fields or count is not None:
                raise ValueError("TCED requires a surface.")
            coefficients.append(SurfaceTCE(surface, float(fields[0])))
            if any(float(value) != 0 for value in fields[1:]):
                native.append(line[0].strip())
        elif key == "MNUM":
            if count is not None or len(fields) not in (1, 2):
                raise ValueError(
                    "Expected a single MNUM count and optional active index."
                )
            count = int(fields[0])
            if len(fields) == 2:
                active = int(fields[1])
        elif key in ("TEMP", "PRES"):
            if count is None or len(fields) < 3:
                raise ValueError(f"Expected system {key} after MNUM.")
            index = int(fields[1])
            row = rows.setdefault(index, {})
            name = "temperature_c" if key == "TEMP" else "pressure_atm"
            # TEMP/PRES scope the operands that follow them. The last
            # occurrence in a configuration also sets its global environment.
            value = float(fields[2])
            _conditions(**{name: value})
            if (
                name in row
                or fields[0] != "0"
                or (fields[3:] and tuple(map(float, fields[3:])) != _FIXED)
            ):
                coupled = True
            row[name] = value
        elif count is not None:
            coupled = True
        elif key in ("GTCE", "CSUM"):
            native.append(line[0].strip())

    if coupled:
        native.extend(operands)

    return ThermalData(
        **header,
        file_format="zmx",
        surface_tce=tuple(coefficients),
        config_count=count,
        active_config=active,
        native_records=tuple(native),
        configs=tuple(ThermalConfig(i, **row) for i, row in sorted(rows.items())),
    ), spans


# Keep token positions for exact edits, including commands sharing a line.
_SEQ_TOKEN = re.compile(
    r"""'[^'\r\n]*'|"[^"\r\n]*"|![^\r\n]*|[;&]|\r\n?|\n|[^\s;!&'"]+|['"]"""
)


def _commands(text):
    words = []
    continued = False
    for token in _SEQ_TOKEN.finditer(text):
        value = token[0]
        if value.startswith("!"):
            continue
        if value == "&":
            continued = True
        elif value == ";" or value.startswith(("\r", "\n")):
            if words and not continued:
                yield words
                words = []
        else:
            if value in ("'", '"'):
                raise ValueError("Unterminated CODE V quote.")
            continued = False
            words.append(token)
    if continued:
        raise ValueError("Incomplete CODE V continuation.")
    if words:
        yield words


def _codev(text):
    header, spans, settings = {}, {}, []
    private = False
    names = {"TEM": "temperature_c", "PRE": "pressure_atm", "ATP": "adjust_index"}
    for words in _commands(text):
        key = words[0][0].upper()
        if private or key == "PRV":
            private = key != "END"
            continue
        if key in ("TMS", "PRS", "TPC", "ENV") or (
            key == "ZOO" and len(words) > 1 and words[1][0].upper() in ("TMS", "PRS")
        ):
            settings.append(words)
            continue
        if key not in names:
            continue
        name = names[key]
        if len(words) != 2 or name in header:
            raise ValueError(f"Expected one scalar CODE V {key} command.")
        value = words[1][0]
        if key == "ATP":
            header[name] = _flag(value, ("Y", "YES"), ("N", "NO"))
        elif key == "PRE":
            header[name] = float(value) / _MMHG_PER_ATM
        else:
            header[name] = float(value)
        spans[name] = words[1]
    if private:
        raise ValueError("Unterminated CODE V private glass catalog.")
    # A later scope, reset or zoom can invalidate an earlier SA assignment.
    # Only promote independent, unique all-surface literals to scalar fields.
    commands = {"TMS": "surface_temperature_c", "PRS": "surface_pressure_atm"}
    keys = [words[0][0].upper() for words in settings]
    if len(set(keys)) != len(keys) or any(
        key not in commands
        or len(words) != 3
        or words[1][0].upper() != "SA"
        or words[2][0].upper() in ("TEM", "PRE")
        for key, words in zip(keys, settings, strict=True)
    ):
        header["native_records"] = tuple(
            " ".join(w[0] for w in row) for row in settings
        )
    else:
        for key, words in zip(keys, settings, strict=True):
            name = commands[key]
            header[name] = float(words[2][0]) / (_MMHG_PER_ATM if key == "PRS" else 1)
            spans[name] = words[2]
    return ThermalData(**header, file_format="seq"), spans


def _read(path):
    fmt = _format(path)
    raw = Path(path).read_bytes()
    bom, encoding = b"", "utf-8"
    for prefix, codec in (
        (codecs.BOM_UTF8, "utf-8"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
    ):
        if raw.startswith(prefix):
            bom, encoding = prefix, codec
            break
    try:
        text = raw[len(bom) :].decode(encoding)
    except UnicodeDecodeError:
        if bom:
            raise
        encoding = "latin-1"
        text = raw.decode(encoding)
    if "\x00" in text:
        raise ValueError("Expected a text lens prescription.")
    data, spans = _zemax(text) if fmt == "zmx" else _codev(text)
    return data, spans, text, bom, encoding


def read_thermal(path) -> ThermalData:
    """Read thermal metadata without loading geometry or executing commands."""
    return _read(path)[0]


def _number(value):
    value = finite(value, "Thermal value")
    return str(int(value)) if value.is_integer() else repr(value)


def _literal(fmt, name, value):
    if name == "adjust_index":
        if type(value) is not bool:
            raise ValueError("adjust_index must be a boolean.")
        return str(int(value)) if fmt == "zmx" else ("Y" if value else "N")
    if fmt == "seq" and name in ("pressure_atm", "surface_pressure_atm"):
        value = finite(value, "Pressure") * _MMHG_PER_ATM
    return _number(value)


def update_thermal(
    source,
    target,
    *,
    temperature_c=None,
    pressure_atm=None,
    adjust_index=None,
    surface_temperature_c=None,
    surface_pressure_atm=None,
):
    """Copy a vendor file, optionally replacing existing scalar header values.

    Changes require a single uncoupled environment. A copy with no changes
    retains every original byte, including solves, comments and private glass.
    """
    data, spans, text, bom, encoding = _read(source)
    fmt = _format(target)
    if fmt != data.file_format:
        raise ValueError("Template and output formats must match.")
    _conditions(temperature_c, pressure_atm)
    _conditions(surface_temperature_c, surface_pressure_atm)
    changes = []
    for name, value in dict(
        temperature_c=temperature_c,
        pressure_atm=pressure_atm,
        adjust_index=adjust_index,
        surface_temperature_c=surface_temperature_c,
        surface_pressure_atm=surface_pressure_atm,
    ).items():
        if value is None:
            continue
        literal = _literal(fmt, name, value)
        if value == getattr(data, name):
            continue
        if name not in spans:
            raise ValueError(f"Template has no {name} field to replace.")
        changes.append((*spans[name].span(), literal))
    if changes and (
        data.native_records or data.configs or (data.config_count or 1) > 1
    ):
        raise ValueError("Cannot change conditions on a coupled or solved template.")
    for start, end, literal in sorted(changes, reverse=True):
        text = text[:start] + literal + text[end:]
    Path(target).write_bytes(bom + text.encode(encoding))


def _write_zemax(text, data, n_surfaces):
    if data.surface_temperature_c is not None or data.surface_pressure_atm is not None:
        raise ValueError("Cannot translate CODE V surface conditions to Zemax.")
    if None in (data.temperature_c, data.pressure_atm, data.adjust_index):
        raise ValueError("ENVD requires temperature_c, pressure_atm and adjust_index.")
    env = f"ENVD {_number(data.temperature_c)} {_number(data.pressure_atm)} {int(data.adjust_index)}"
    text, edits = re.subn(r"(?m)^ENVD .*$", env, text)
    if edits != 1:
        raise ValueError("Expected one ENVD in the nominal export.")
    pending = {item.surface: item.cte_ppm_k for item in data.surface_tce}
    if any(not 1 <= index <= n_surfaces for index in pending):
        raise ValueError("TCED requires a physical surface in the exported lens.")
    surface = None
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        fields = line.split()
        if fields[:1] == ["SURF"]:
            surface = int(fields[1])
        elif fields[:1] == ["DISZ"] and surface in pending:
            cte = _number(pending.pop(surface))
            lines[i] = f"    TCED {cte} 0 0\n" + line
    if pending:
        raise ValueError("Could not locate all TCED spacings in the nominal export.")
    text = "".join(lines)

    if not data.configs:
        if data.config_count not in (None, 1):
            raise ValueError("Cannot recreate an unrelated MNUM block.")
        if data.config_count == 1:
            text += "MNUM 1 1\n"
        return text
    count = data.config_count or len(data.configs)
    if len(data.configs) != count or any(
        i != c.index for i, c in enumerate(data.configs, 1)
    ):
        raise ValueError("Export configurations in consecutive order starting at 1.")
    active = data.active_config or 1
    text += f"MNUM {count} {active}\n"
    suffix = " ".join(map(str, _FIXED))
    for key, name in (("TEMP", "temperature_c"), ("PRES", "pressure_atm")):
        values = [getattr(c, name) for c in data.configs]
        if all(value is None for value in values):
            continue
        if None in values or values[active - 1] != getattr(data, name):
            raise ValueError(f"Supply all {key} values and match the active ENVD.")
        for i, value in enumerate(values, 1):
            text += f"{key} 0 {i} {_number(value)} {suffix}\n"
    return text


def _write_codev(text, data):
    if data.surface_tce or data.configs or data.config_count is not None:
        raise ValueError(
            "Cannot translate Zemax surface or configuration data to CODE V."
        )
    lines = []
    for key, name in (
        ("TEM", "temperature_c"),
        ("PRE", "pressure_atm"),
        ("ATP", "adjust_index"),
    ):
        value = getattr(data, name)
        if value is not None:
            lines.append(f"    {key}   {_literal('seq', name, value)}\n")
    settings = []
    for key, name in (
        ("TMS", "surface_temperature_c"),
        ("PRS", "surface_pressure_atm"),
    ):
        value = getattr(data, name)
        if value is not None:
            settings.append(f"    {key} SA {_literal('seq', name, value)}\n")
    if not lines and not settings:
        raise ValueError("Specify a CODE V condition.")
    if settings:
        text, edits = re.subn(r"(?m)^(?=GO\b)", "".join(settings), text)
        if edits != 1:
            raise ValueError("Expected one GO in the nominal export.")
    text, edits = re.subn(r"(?m)^(?=[ \t]*INI\b)", "".join(lines), text)
    if edits != 1:
        raise ValueError("Expected one INI in the nominal export.")
    return text


def write_thermal(lens: GeoLens, path, data: ThermalData):
    """Export a nominal GeoLens with explicit thermal settings.

    ZMX configuration rows set fixed environmental operands only. Surface
    dimensions remain nominal. Use the vendor's thermal tools for pickups.
    For files with native solves, use update_thermal on the original instead.
    """
    fmt = _format(path)
    if data.file_format not in (None, fmt):
        raise ValueError(
            "Reference and operating conditions cannot be translated implicitly."
        )
    if data.native_records:
        raise ValueError("Cannot transfer native records onto new geometry.")
    if any(isinstance(face.mat2, ThermalGlass) for face in lens.surfaces):
        raise ValueError("Export the reference lens, before thermal transformation.")
    with TemporaryDirectory() as directory:
        temp = Path(directory) / f"nominal.{fmt}"
        if fmt == "zmx":
            lens.write_lens_zmx(str(temp))
            text = _write_zemax(
                temp.read_text(encoding="utf-8"), data, len(lens.surfaces)
            )
        else:
            lens.write_lens_seq(str(temp))
            text = _write_codev(temp.read_text(encoding="utf-8"), data)
    Path(path).write_text(text, encoding="utf-8")
