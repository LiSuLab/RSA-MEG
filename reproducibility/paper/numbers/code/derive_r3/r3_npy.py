"""Registry batch R3: a stdlib reader for .npy members of .npz archives (no numpy, no pickle).

Supports little-endian float64/float32, int64/int32/int16/int8, uint8/uint16/uint32/uint64, bool and unicode ('<U')
arrays in C or Fortran order. Object arrays (pickled) are refused. Returns (shape, flat list in C order)."""
import ast
import struct
import zipfile

_FMT = {"<f8": "d", "<f4": "f", "<i8": "q", "<i4": "i", "<i2": "h", "|i1": "b", "|u1": "B", "<u2": "H", "<u4": "I",
        "<u8": "Q", "|b1": "?"}


def _parse(buf):
    if buf[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy member")
    major = buf[6]
    if major == 1:
        hl = struct.unpack("<H", buf[8:10])[0]
        off = 10
    else:
        hl = struct.unpack("<I", buf[8:12])[0]
        off = 12
    hdr = ast.literal_eval(buf[off:off + hl].decode("latin1"))
    data = buf[off + hl:]
    descr, fortran, shape = hdr["descr"], hdr["fortran_order"], tuple(hdr["shape"])
    n = 1
    for s in shape:
        n *= s
    if descr in _FMT:
        c = _FMT[descr]
        vals = list(struct.unpack("<%d%s" % (n, c), data[:n * struct.calcsize("<" + c)]))
    elif descr.startswith("<U"):
        w = int(descr[2:])
        vals = [data[i * 4 * w:(i + 1) * 4 * w].decode("utf-32-le").rstrip("\x00") for i in range(n)]
    else:
        raise ValueError("unsupported dtype %r" % descr)
    if fortran and len(shape) > 1:
        vals = _f_to_c(vals, shape)
    return shape, vals


def _f_to_c(vals, shape):
    """Reorder a Fortran-ordered flat list to C order."""
    nd = len(shape)
    out = [None] * len(vals)
    strides_f = [1] * nd
    for i in range(1, nd):
        strides_f[i] = strides_f[i - 1] * shape[i - 1]
    strides_c = [1] * nd
    for i in range(nd - 2, -1, -1):
        strides_c[i] = strides_c[i + 1] * shape[i + 1]
    for fi, v in enumerate(vals):
        rem, ci = fi, 0
        for d in range(nd):
            idx = rem % shape[d]
            rem //= shape[d]
            ci += idx * strides_c[d]
        out[ci] = v
    return out


def names(path):
    with zipfile.ZipFile(path) as z:
        return [n[:-4] for n in z.namelist() if n.endswith(".npy")]


def load(path, name):
    """(shape, flat C-order list) of array `name` in the .npz at `path`."""
    with zipfile.ZipFile(path) as z:
        return _parse(z.read(name + ".npy"))


def header(path, name):
    with zipfile.ZipFile(path) as z:
        with z.open(name + ".npy") as f:
            buf = f.read(4096)
    major = buf[6]
    hl = struct.unpack("<H", buf[8:10])[0] if major == 1 else struct.unpack("<I", buf[8:12])[0]
    off = 10 if major == 1 else 12
    return ast.literal_eval(buf[off:off + hl].decode("latin1"))
