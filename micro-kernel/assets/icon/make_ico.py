"""Pack PNG renders of heihachi.svg into heihachi.ico (PNG-compressed entries).

    node render.mjs heihachi.svg png   # writes png/icon-<size>.png and png/preview.png
    python make_ico.py                 # writes heihachi.ico from them
"""
import struct
from pathlib import Path

HERE = Path(__file__).parent
SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]


def main() -> None:
    pngs = [(s, (HERE / 'png' / f'icon-{s}.png').read_bytes()) for s in SIZES]
    header = struct.pack('<HHH', 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries, blobs = b'', b''
    for size, data in pngs:
        dim = 0 if size >= 256 else size  # 0 means 256 in an ICONDIRENTRY
        entries += struct.pack('<BBBBHHII', dim, dim, 0, 0, 1, 32, len(data), offset + len(blobs))
        blobs += data
    (HERE / 'heihachi.ico').write_bytes(header + entries + blobs)
    print(f'heihachi.ico: {len(pngs)} sizes, {6 + len(entries) + len(blobs)} bytes')


if __name__ == '__main__':
    main()
