"""Independent, standard-library verification of completed OSRT-FG artifacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

ARMS = ('FGV2_anchor',)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_tree(value, path='row'):
    if isinstance(value, float):
        require(math.isfinite(value), f'Nonfinite value at {path}')
    elif isinstance(value, dict):
        for key, item in value.items():
            finite_tree(item, f'{path}.{key}')
    elif isinstance(value, list):
        for i, item in enumerate(value):
            finite_tree(item, f'{path}[{i}]')


def close(actual, expected, message):
    require(math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9), message)


def paeth(a, b, c):
    prediction = a + b - c
    distances = (abs(prediction-a), abs(prediction-b), abs(prediction-c))
    return (a, b, c)[distances.index(min(distances))]


def rgb_png(path):
    data = Path(path).read_bytes()
    require(data[:8] == b'\x89PNG\r\n\x1a\n', 'Invalid PNG signature')
    offset, compressed, dimensions = 8, bytearray(), None
    while offset < len(data):
        size = struct.unpack_from('>I', data, offset)[0]
        kind = data[offset+4:offset+8]
        payload = data[offset+8:offset+8+size]
        require(len(payload) == size, 'Truncated PNG chunk')
        crc = struct.unpack_from('>I', data, offset+8+size)[0]
        require(zlib.crc32(kind+payload) & 0xffffffff == crc, 'PNG CRC mismatch')
        if kind == b'IHDR':
            width, height, depth, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', payload)
            require((width, height, depth, color, compression, filtering, interlace) ==
                    (224, 224, 8, 2, 0, 0, 0), 'Expected RGB8 noninterlaced224x224 PNG')
            dimensions = width, height
        elif kind == b'IDAT':
            compressed.extend(payload)
        elif kind == b'IEND':
            break
        offset += size+12
    require(dimensions is not None, 'PNG lacks IHDR')
    width, height = dimensions
    raw = zlib.decompress(compressed)
    stride = width*3
    require(len(raw) == height*(stride+1), 'Wrong PNG pixel payload length')
    pixels, previous = bytearray(), bytearray(stride)
    for y in range(height):
        start = y*(stride+1)
        mode = raw[start]
        require(mode in range(5), 'Unknown PNG row filter')
        row = bytearray(raw[start+1:start+1+stride])
        for x in range(stride):
            a = row[x-3] if x >= 3 else 0
            b = previous[x]
            c = previous[x-3] if x >= 3 else 0
            predictor = (0, a, b, (a+b)//2, paeth(a, b, c))[mode]
            row[x] = (row[x]+predictor) & 255
        pixels.extend(row)
        previous = row
    return bytes(pixels), hashlib.sha256(data).hexdigest()


