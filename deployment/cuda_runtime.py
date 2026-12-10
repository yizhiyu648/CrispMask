"""Minimal ctypes CUDA runtime wrapper and zero-allocation letterbox preprocessing for Jetson benchmarks."""
import ctypes as C
import ctypes.util
import cv2
import numpy as np


class Cuda:
    """Thin ctypes wrapper over libcudart with explicit signatures and error checking."""

    def __init__(self):
        lib = None
        for cand in (
            "libcudart.so",
            "libcudart.so.12",
            "libcudart.so.11.0",
            "/usr/local/cuda/lib64/libcudart.so",
            ctypes.util.find_library("cudart"),
        ):
            if not cand:
                continue
            try:
                lib = C.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not load libcudart shared library")
        self.lib = lib
        self._bind("cudaGetErrorString", [C.c_int], C.c_char_p)
        self._bind("cudaMalloc", [C.POINTER(C.c_void_p), C.c_size_t], C.c_int)
        self._bind("cudaFree", [C.c_void_p], C.c_int)
        self._bind("cudaStreamCreate", [C.POINTER(C.c_void_p)], C.c_int)
        self._bind("cudaStreamSynchronize", [C.c_void_p], C.c_int)
        self._bind("cudaEventCreate", [C.POINTER(C.c_void_p)], C.c_int)
        self._bind("cudaEventRecord", [C.c_void_p, C.c_void_p], C.c_int)
        self._bind("cudaEventSynchronize", [C.c_void_p], C.c_int)
        self._bind("cudaEventElapsedTime", [C.POINTER(C.c_float), C.c_void_p, C.c_void_p], C.c_int)
        self._bind("cudaMemcpyAsync", [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p], C.c_int)

    def _bind(self, name, argtypes, restype=C.c_int):
        fn = getattr(self.lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc != 0:
            msg = self.lib.cudaGetErrorString(rc)
            err = msg.decode(errors="replace") if msg else f"code {rc}"
            raise RuntimeError(f"{name} failed: rc={rc} ({err})")
        return rc


_lb_canvas = np.empty((640, 640, 3), np.uint8)
_lb_rgb = np.empty((640, 640, 3), np.uint8)
_scale = np.float32(1.0 / 255.0)


def letterbox_into(image, planes, size=640):
    """Letterbox BGR `image` to size x size and write RGB NCHW float32 into `planes` (3, size*size)."""
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    left, top = round((size - nw) / 2 - 0.1), round((size - nh) / 2 - 0.1)
    _lb_canvas.fill(114)
    if nw == w and nh == h:
        _lb_canvas[top:top + nh, left:left + nw] = image
    else:
        _lb_canvas[top:top + nh, left:left + nw] = cv2.resize(
            image, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
    cv2.cvtColor(_lb_canvas, cv2.COLOR_BGR2RGB, dst=_lb_rgb)
    rgb = _lb_rgb.reshape(-1, 3)
    for i in range(3):
        np.multiply(rgb[:, i], _scale, out=planes[i])
    return planes
