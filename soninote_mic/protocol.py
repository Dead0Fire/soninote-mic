"""SoniNote (W20 / CB08 / QS668) BLE protocol framing and constants."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Iterator, Optional

MAGIC = 0x5A
HEADER_LEN = 6
MAX_DATA_LEN = 8192

SERVICE_UUID = "0000ae20-0000-1000-8000-00805f9b34fb"
CHAR_WRITE = "0000ae21-0000-1000-8000-00805f9b34fb"
CHAR_NOTIFY_MAIN = "0000ae22-0000-1000-8000-00805f9b34fb"
CHAR_NOTIFY_KEY = "0000ae23-0000-1000-8000-00805f9b34fb"

DEVICE_NAME_KEYWORDS = ("cb08", "qs668", "soninote")
W20_PRODUCT_TYPE = 0x01
OPUS_FRAME_BYTES = 40  # 20 ms @ 16 kHz (~16 kbps raw Opus)

# Frame types
TYPE_CONTROL = 0
TYPE_REALTIME = 1
TYPE_FILE = 2
TYPE_KEY = 3

# Control commands (TYPE=0)
CTRL_GET_BATTERY = 3
CTRL_BATTERY_RESP = 4
CTRL_GET_VERSION = 10
CTRL_VERSION_RESP = 11
BATTERY_CHARGING = 110

# Realtime audio commands (TYPE=1)
RT_START = 0
RT_AUDIO_DATA = 1
RT_STOP = 2
RT_PAUSE_RESUME = 3
RT_DEV_STATE = 4

# Key / Gain commands (TYPE=3)
KEY_REC_SAVE = 3
KEY_REC_SAVE_RESP = 4
KEY_GET_STATE = 19
KEY_STATE_RESP = 20
KEY_GET_GAIN = 25
KEY_GAIN_RESP = 26
KEY_SET_GAIN = 27
KEY_SET_GAIN_RESP = 28

# File commands (TYPE=2, used for optional session temp-file cleanup)
FILE_LIST_REQ = 0
FILE_LIST_DATA = 1
FILE_DELETE_ONE = 8
FILE_DELETE_ONE_RESP = 13
FILE_LIST_DONE = 18
LIST_ENTRY_LEN = 28
LIST_NAME_LEN = 20


def decode_file_list_raw(body: bytes) -> list[tuple[str, bytes]]:
    """Decode 2-1 file list into [(name, raw_28b_entry), ...]."""
    if len(body) < 4:
        return []
    (count,) = struct.unpack_from(">I", body, 0)
    entries: list[tuple[str, bytes]] = []
    offset = 4
    for _ in range(count):
        if offset + LIST_ENTRY_LEN > len(body):
            break
        raw = body[offset : offset + LIST_ENTRY_LEN]
        name = raw[8 : 8 + LIST_NAME_LEN].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        entries.append((name, raw))
        offset += LIST_ENTRY_LEN
    return entries

# CRC-16/XMODEM lookup table (poly 0x1021, init 0x0000)
_CRC_TABLE = []
for _b in range(256):
    _c = _b << 8
    for _ in range(8):
        _c = ((_c << 1) ^ 0x1021) & 0xFFFF if (_c & 0x8000) else ((_c << 1) & 0xFFFF)
    _CRC_TABLE.append(_c)


def crc16_xmodem(data: bytes, crc: int = 0x0000) -> int:
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[((crc >> 8) ^ b) & 0xFF]
    return crc


class SeqGenerator:
    def __init__(self) -> None:
        self._seq = -1

    def next(self) -> int:
        self._seq = (self._seq + 1) & 0xFF
        return self._seq


def build_frame(seq: int, data: bytes) -> bytes:
    length = struct.pack("<H", len(data))
    crc = crc16_xmodem(length + data)
    return bytes([MAGIC, seq & 0xFF]) + struct.pack("<H", crc) + length + data


def build_command(seq: int, type_: int, cmd: int, params: bytes = b"") -> bytes:
    return build_frame(seq, bytes([type_, cmd]) + params)


def decode_w20_mac(manufacturer_data: dict[int, bytes]) -> Optional[str]:
    """Decode XOR-0x35 W20 manufacturer data into MAC address string."""
    for company_id, payload in manufacturer_data.items():
        if len(payload) != 5:
            continue
        raw = company_id.to_bytes(2, "little") + payload
        decoded = bytes(b ^ 0x35 for b in raw)
        if decoded[0] == W20_PRODUCT_TYPE:
            return decoded[1:].hex(":").upper()
    return None


@dataclass
class Frame:
    seq: int
    data: bytes

    @property
    def type(self) -> int:
        return self.data[0]

    @property
    def cmd(self) -> Optional[int]:
        return self.data[1] if len(self.data) >= 2 else None

    @property
    def is_ack(self) -> bool:
        return len(self.data) == 1

    @property
    def body(self) -> bytes:
        return self.data[2:] if len(self.data) >= 2 else b""


class CrcError(Exception):
    pass


class FrameParser:
    """Streaming frame parser for AE22 / AE23 notifications."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.crc_errors = 0

    def feed(self, chunk: bytes) -> Iterator[Frame]:
        self._buf.extend(chunk)
        while True:
            frame = self._try_parse_one()
            if frame is None:
                return
            yield frame

    def _try_parse_one(self) -> Optional[Frame]:
        buf = self._buf
        while buf and buf[0] != MAGIC:
            buf.pop(0)
        if len(buf) < HEADER_LEN:
            return None
        seq = buf[1]
        crc_recv, length = struct.unpack_from("<HH", buf, 2)
        if length > MAX_DATA_LEN:
            del buf[0]
            return self._try_parse_one()
        if len(buf) < HEADER_LEN + length:
            return None
        data = bytes(buf[HEADER_LEN : HEADER_LEN + length])
        crc_calc = crc16_xmodem(bytes(buf[4:6]) + data)
        if crc_calc != crc_recv:
            self.crc_errors += 1
            del buf[0]
            raise CrcError(f"CRC mismatch seq={seq}")
        del buf[: HEADER_LEN + length]
        if length == 0:
            return self._try_parse_one()
        return Frame(seq=seq, data=data)

    def reset(self) -> None:
        self._buf.clear()
