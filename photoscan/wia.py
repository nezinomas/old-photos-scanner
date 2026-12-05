"""Drive a flatbed scanner through Windows Image Acquisition (WIA 2.0 Automation).

Only works on Windows, with pywin32 installed.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

# WIA property IDs (wiadef.h)
DPS_DOCUMENT_HANDLING_SELECT = 3088
DPS_HORIZONTAL_BED_SIZE = 3074  # thousandths of an inch
DPS_VERTICAL_BED_SIZE = 3075
IPS_CUR_INTENT = 6146
IPS_XRES = 6147
IPS_YRES = 6148
IPS_XPOS = 6149
IPS_YPOS = 6150
IPS_XEXTENT = 6151
IPS_YEXTENT = 6152
IPA_DATATYPE = 4103
IPA_DEPTH = 4104

INTENT_COLOR = 1
DATATYPE_COLOR = 3
FLATBED = 2

FORMAT_BMP = "{B96B3CAB-0728-11D3-9D7B-0000F81EF32E}"
FORMAT_PNG = "{B96B3CAF-0728-11D3-9D7B-0000F81EF32E}"
FORMAT_TIFF = "{B96B3CB1-0728-11D3-9D7B-0000F81EF32E}"

SCANNER_DEVICE = 1


class ScannerError(RuntimeError):
    pass


def _client():
    try:
        import pythoncom
        import win32com.client
    except ImportError as e:  # pragma: no cover - Windows only
        raise ScannerError("pywin32 is not installed (Windows only).") from e
    pythoncom.CoInitialize()
    return win32com.client


def _find(props, pid):
    for p in props:
        try:
            if int(p.PropertyID) == pid:
                return p
        except Exception:
            continue
    return None


def _get(props, pid, default=None):
    p = _find(props, pid)
    return p.Value if p is not None else default


def _set(props, pid, value, log=None) -> bool:
    p = _find(props, pid)
    if p is None:
        if log:
            log(f"  (scanner has no property {pid})")
        return False
    try:
        p.Value = value
        return True
    except Exception as e:
        if log:
            log(f"  could not set property {pid} ({p.Name}) to {value}: {e}")
        return False


def list_scanners() -> list[dict]:
    w = _client()
    dm = w.Dispatch("WIA.DeviceManager")
    out = []
    for info in dm.DeviceInfos:
        if int(info.Type) != SCANNER_DEVICE:
            continue
        name = None
        for p in info.Properties:
            if p.Name == "Name":
                name = p.Value
        out.append({"id": info.DeviceID, "name": name or info.DeviceID})
    return out


def describe(device_id: str | None = None) -> str:
    """Human-readable dump of the scanner's properties (for troubleshooting)."""
    dev, item = _connect(device_id)
    lines = ["Device properties:"]
    for p in dev.Properties:
        lines.append(f"  {p.PropertyID:>5} {p.Name}: {p.Value}")
    lines.append("Items:")
    for it in dev.Items:
        lines.append(f"  item: {_get(it.Properties, 4098, '?')}")
    lines.append("Scan item properties:")
    for p in item.Properties:
        ro = " (read-only)" if p.IsReadOnly else ""
        lines.append(f"  {p.PropertyID:>5} {p.Name}: {p.Value}{ro}")
    return "\n".join(lines)


def _connect(device_id: str | None):
    w = _client()
    dm = w.Dispatch("WIA.DeviceManager")
    chosen = None
    for info in dm.DeviceInfos:
        if int(info.Type) != SCANNER_DEVICE:
            continue
        if device_id is None or info.DeviceID == device_id:
            chosen = info
            break
    if chosen is None:
        raise ScannerError(
            "No WIA scanner found. Is the scanner switched on and plugged in? "
            "Run 'scan.bat devices' to list scanners."
        )
    dev = chosen.Connect()
    items = list(dev.Items)
    if not items:
        raise ScannerError("The scanner exposes no scan items.")
    return dev, items[0]


class Scanner:
    def __init__(self, device_id: str | None = None, log=print):
        self.device_id = device_id
        self.log = log
        dev, _ = _connect(device_id)
        self.bed_w_in = (_get(dev.Properties, DPS_HORIZONTAL_BED_SIZE, 8500) or 8500) / 1000.0
        self.bed_h_in = (_get(dev.Properties, DPS_VERTICAL_BED_SIZE, 11700) or 11700) / 1000.0

    def scan(self, dpi: int) -> np.ndarray:
        """Scan the whole bed in colour at `dpi`; return a BGR numpy image."""
        import cv2

        dev, item = _connect(self.device_id)
        _set(dev.Properties, DPS_DOCUMENT_HANDLING_SELECT, FLATBED)
        props = item.Properties
        _set(props, IPS_CUR_INTENT, INTENT_COLOR, self.log)
        _set(props, IPA_DATATYPE, DATATYPE_COLOR)
        _set(props, IPA_DEPTH, 24)
        _set(props, IPS_XRES, dpi, self.log)
        _set(props, IPS_YRES, dpi, self.log)
        _set(props, IPS_XPOS, 0)
        _set(props, IPS_YPOS, 0)
        # Whole bed: use the largest extent the driver allows at this resolution.
        for pid, inches in ((IPS_XEXTENT, self.bed_w_in), (IPS_YEXTENT, self.bed_h_in)):
            p = _find(props, pid)
            if p is None:
                continue
            want = int(inches * dpi)
            try:
                want = min(want, int(p.SubTypeMax))
            except Exception:
                pass
            _set(props, pid, want, self.log)
        actual = _get(props, IPS_XRES, dpi)
        if actual and int(actual) != int(dpi):
            self.log(f"  note: scanner reports {actual} dpi instead of {dpi}")

        img_file = None
        last_err = None
        for fmt in (FORMAT_BMP, FORMAT_TIFF, FORMAT_PNG):
            try:
                img_file = item.Transfer(fmt)
                break
            except Exception as e:  # driver may refuse a format
                last_err = e
        if img_file is None:
            raise ScannerError(f"Scan failed: {last_err}")

        ext = {FORMAT_BMP: "bmp", FORMAT_TIFF: "tif", FORMAT_PNG: "png"}.get(
            str(img_file.FormatID).upper(), str(img_file.FileExtension or "bmp")
        )
        fd, tmp = tempfile.mkstemp(suffix="." + ext)
        os.close(fd)
        os.remove(tmp)  # WIA refuses to overwrite
        try:
            img_file.SaveFile(tmp)
            data = np.fromfile(tmp, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
        if img is None:
            raise ScannerError("Could not read the image the scanner returned.")
        return img
