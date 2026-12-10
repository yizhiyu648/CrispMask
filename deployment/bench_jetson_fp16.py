"""bench_final6.py -- FINAL deployment latency for HRONLY_s0 (YOLO26s-seg derived) on a Jetson.

Extended from the earlier 320x320 prototype benchmark to close its two fidelity gaps:

  1. bench_final5 rescores on the 320x320 prototypes; the evaluator upsamples to 640x640 first.
  2. bench_final5 never renders the final masks, so its latency omits the last stage.

The timed per-frame pipeline is exactly what the evaluator scores:

  preprocess -> final_fp16.engine (raw, proto, quality, conf)
             -> decode + NMS  (conf 0.25, IoU 0.7, max_det 300)
             -> final_compose.engine  (n,320,320 logits)
             -> FINAL MASKS: bilinear 320->640 upsample (align_corners=False) > 0, zeroed
                outside the detection box (crop_mask semantics)
             -> FINAL SCORES: conf x E[IoU], E[IoU] = I/U over the 640-resolution logits z
                inside int_box(det), p = sigmoid(z/1.5), M = z>0, I = sum(M p),
                U = sum(M) + sum((1-M) p).  Without rescoring the final score is the raw score.

The 640 upsample is computed per detection on its box ROI. Bilinear with align_corners=False
reads only a 2x2 neighbourhood, so a ROI whose source bounds come from the same index/weight
tables returns exactly the values the full-canvas interpolation would; final_upsample_check.py
reports the measured agreement with torch's F.interpolate on this device.

Accuracy-free levers, each measured and each kept only if bit-exact and faster:
  (a) compose buffers preallocated once for max_det=300; per frame only set_input_shape + copy
  (b) CUDA graph around the static-shape model engine
  (c) zero-copy input: cudaHostAlloc(mapped) + cudaHostGetDevicePointer, no 4.9 MB H2D

--mode dump writes per-image mask hashes and exact scores so two configurations can be compared
for bit-exactness. LATENCY only; AP is measured by final_int8_ap.py. Nothing is estimated.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import cv2
import tensorrt as trt

R = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(R))
from cuda_runtime import Cuda, letterbox_into

cv2.setNumThreads(1)
try:
    import torch
    torch.set_num_threads(2)
except Exception:
    pass


CU = None            # module-level runtime handle (see Cu.__init__ / get_cu)
_FREE = None         # module-level cudaFree, snapshotted while the process is healthy
_ALLOC = None        # module-level cudaMalloc, likewise


def get_cu():
    """One runtime handle for the whole process. cudaFree is pulled out to module scope here:
    TensorRT frees its allocations while the interpreter is already tearing down, when the
    allocator object's own attributes may have been cleared by pybind11, and a plain
    module-global function pointer cannot be cleared out from under the callback."""
    global CU, _FREE, _ALLOC
    if CU is None:
        CU = Cu()
        _decl(CU.lib, 'cudaMalloc', [C.POINTER(C.c_void_p), C.c_size_t], C.c_int)
        _decl(CU.lib, 'cudaFree', [C.c_void_p], C.c_int)
        _ALLOC = CU.lib.cudaMalloc
        _FREE = CU.lib.cudaFree
    return CU


def _decl(lib, name, argtypes, restype=C.c_int):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


class CountingAllocator(trt.IGpuAllocator):
    """Every device allocation TensorRT makes (engine, execution context, per-shape activation
    memory) goes through this, so 'no allocation in the timed loop' is counted rather than
    assumed. The runtime wrapper's own cudaMalloc/cudaFree calls are counted separately."""

    def __init__(self, cu):
        trt.IGpuAllocator.__init__(self)
        # cudaMalloc/cudaFree are reached through module globals, not attributes of this
        # object: TensorRT calls deallocate while the interpreter is tearing down, and by then
        # pybind11 may already have cleared the instance dict.
        global _FREE, _ALLOC
        cudart = cu.lib
        _decl(cudart, 'cudaMalloc', [C.POINTER(C.c_void_p), C.c_size_t], C.c_int)
        _decl(cudart, 'cudaFree', [C.c_void_p], C.c_int)
        _ALLOC = cudart.cudaMalloc
        _FREE = cudart.cudaFree
        self.calls = []                     # (kind, nbytes, align)

    def allocate(self, size, alignment, flags):
        p = C.c_void_p()
        alloc = _ALLOC
        if alloc is None:                  # get_cu() has not run: bind from the module handle
            alloc = get_cu().lib.cudaMalloc
        rc = alloc(C.byref(p), C.c_size_t(int(size)))
        if rc != 0 or not p.value:
            raise RuntimeError(f'allocator cudaMalloc({int(size)}) rc={rc}')
        self.calls.append(('alloc', int(size), int(alignment)))
        return int(p.value)

    def reallocate(self, address, size, alignment, flags):
        self.calls.append(('realloc', int(size), int(alignment)))
        return 0

    def deallocate(self, address):
        try:
            self.calls.append(('free', 0, 0))
        except Exception:
            pass
        try:
            free = _FREE
            if free is not None:
                free(C.c_void_p(int(address)))
        except Exception as exc:            # never let teardown become a TRT error path
            print(f'  [warn] allocator deallocate({address}): {type(exc).__name__}: {exc}',
                  flush=True)
        return True

    def allocate_async(self, size, alignment, flags, stream):
        return self.allocate(size, alignment, flags)

    def deallocate_async(self, address, stream):
        return self.deallocate(address)


class Cu:
    """CUDA runtime handle: the validated frozen_runner.Cuda plus explicit signatures for the
    functions this script adds. Calling an undeclared ctypes function with pointer arguments
    has segfaulted in this project, so every added function is declared before use."""

    def __init__(self):
        self.cuda = Cuda()
        self.lib = self.cuda.lib
        for name, types, res in (
            ('cudaHostAlloc', [C.POINTER(C.c_void_p), C.c_size_t, C.c_uint], C.c_int),
            ('cudaHostGetDevicePointer', [C.POINTER(C.c_void_p), C.c_void_p, C.c_uint], C.c_int),
            ('cudaStreamBeginCapture', [C.c_void_p, C.c_int], C.c_int),
            ('cudaStreamEndCapture', [C.c_void_p, C.POINTER(C.c_void_p)], C.c_int),
            ('cudaGraphLaunch', [C.c_void_p, C.c_void_p], C.c_int),
            ('cudaGraphDestroy', [C.c_void_p], C.c_int),
            ('cudaGraphExecDestroy', [C.c_void_p], C.c_int),
            ('cudaMemGetInfo', [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)], C.c_int),
        ):
            _decl(self.lib, name, types, res)
        self.graph_instantiate = None
        # CUDA 12's cudaGraphInstantiate is (cudaGraphExec_t*, cudaGraph_t, unsigned long long).
        for nm in ('cudaGraphInstantiate', 'cudaGraphInstantiateWithFlags'):
            try:
                _decl(self.lib, nm, [C.POINTER(C.c_void_p), C.c_void_p, C.c_ulonglong], C.c_int)
                self.graph_instantiate = nm
                break
            except AttributeError:
                continue
        if self.graph_instantiate is None:
            raise RuntimeError('no cudaGraphInstantiate* symbol in libcudart')
        self.malloc_calls = 0
        self.free_calls = 0
        self.alloc_log = []

    def call(self, name, *args):
        return self.cuda.call(name, *args)

    def malloc(self, nbytes, tag=''):
        ptr = C.c_void_p()
        self.cuda.call('cudaMalloc', C.byref(ptr), C.c_size_t(int(nbytes)))
        self.malloc_calls += 1
        self.alloc_log.append(('malloc', tag, int(nbytes)))
        return ptr

    def free(self, ptr, tag=''):
        self.cuda.call('cudaFree', ptr)
        self.free_calls += 1
        self.alloc_log.append(('free', tag, 0))

    def meminfo(self):
        freeb = C.c_size_t()
        self.cuda.call('cudaMemGetInfo', C.byref(freeb), C.byref(C.c_size_t()))
        return int(freeb.value)


class Eng:
    def __init__(self, path, cu, label, profile=None, max_profile=None, prealloc=False,
                 zerocopy=False, use_graph=False, count_trt_allocs=True):
        self.cu = cu
        self.label = label
        self.prealloc = prealloc
        self.zerocopy = zerocopy
        self.use_graph = use_graph
        self.host_ptr = None
        self.graph = self.graphexec = None
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.trt_alloc = CountingAllocator(cu) if count_trt_allocs else None
        if self.trt_alloc is not None:
            self.runtime.gpu_allocator = self.trt_alloc
        blob = pathlib.Path(path).read_bytes()
        self.path = str(path)
        self.engine = self.runtime.deserialize_cuda_engine(blob)
        assert self.engine is not None, f'deserialize failed: {path}'
        self.context = self.engine.create_execution_context()
        self.stream = C.c_void_p()
        self.begin, self.end = C.c_void_p(), C.c_void_p()
        cu.call('cudaStreamCreate', C.byref(self.stream))
        cu.call('cudaEventCreate', C.byref(self.begin))
        cu.call('cudaEventCreate', C.byref(self.end))
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.host, self.device, self.shapes, self.cur = {}, {}, {}, {}
        for n, shp in (max_profile if prealloc else profile or {}).items():
            self.context.set_input_shape(n, tuple(int(v) for v in shp))
            self.shapes[n] = tuple(int(v) for v in shp)
        for n in self.names:
            shp = tuple(int(v) for v in self.context.get_tensor_shape(n))
            if any(v < 0 for v in shp):
                continue
            self._alloc(n, shp)
        if prealloc:
            for n, shp in (profile or {}).items():
                self._set_shape(n, shp)
        if zerocopy:
            self.zero_copy_info = self.bind_mapped_input('images')
        else:
            self.zero_copy_info = None

    def _alloc(self, name, shape):
        shape = tuple(int(v) for v in shape)
        if name in self.host:
            if self.prealloc:          # keep the max buffer; only the logical shape moves
                self.cur[name] = shape
                return
            if self.host[name].shape == shape:
                self.cur[name] = shape
                return
            self.cu.free(self.device[name], f'{self.label}:{name}')
        self.host[name] = np.empty(shape, dtype=np.float32)
        self.device[name] = self.cu.malloc(self.host[name].nbytes, f'{self.label}:{name}')
        assert self.context.set_tensor_address(name, self.device[name].value), f'bind failed {name}'
        self.shapes[name] = shape
        self.cur[name] = shape

    def bind_mapped_input(self, name):
        """lever (c): allocate mapped pinned memory and bind the engine input to its device
        pointer, so the preprocessed image never has to be copied across the bus."""
        shape = self.cur[name]
        nbytes = int(np.prod(shape)) * 4
        hp = C.c_void_p()
        rc = self.cu.lib.cudaHostAlloc(C.byref(hp), C.c_size_t(nbytes), C.c_uint(2))
        if rc != 0:
            msg = self.cu.lib.cudaGetErrorString(rc).decode()
            raise RuntimeError(f'cudaHostAlloc(mapped, {nbytes}) rc={rc} ({msg})')
        dp = C.c_void_p()
        rc2 = self.cu.lib.cudaHostGetDevicePointer(C.byref(dp), hp, C.c_uint(0))
        if rc2 != 0:
            msg = self.cu.lib.cudaGetErrorString(rc2).decode()
            raise RuntimeError(f'cudaHostGetDevicePointer rc={rc2} ({msg})')
        arr = np.ctypeslib.as_array(C.cast(hp, C.POINTER(C.c_float)), shape=(nbytes // 4,))
        self.host_ptr = hp
        self.host[name] = arr.reshape(shape)
        self.device[name] = dp
        self.cur[name] = shape
        self.shapes[name] = shape
        assert self.context.set_tensor_address(name, dp.value), f'mapped bind failed {name}'
        return {'cudaHostAlloc_rc': int(rc), 'cudaHostGetDevicePointer_rc': int(rc2),
                'host_ptr': int(hp.value), 'device_ptr': int(dp.value),
                'unified_address': int(hp.value) == int(dp.value), 'bytes': nbytes}

    def _set_shape(self, name, shape):
        shape = tuple(int(v) for v in shape)
        if self.shapes.get(name) == shape:
            return
        self.context.set_input_shape(name, shape)
        self.shapes[name] = shape
        for n in self.names:
            shp = tuple(int(v) for v in self.context.get_tensor_shape(n))
            if any(v < 0 for v in shp):
                continue
            self._alloc(n, shp)

    def alias(self, name, ptr):
        self.device[name] = C.c_void_p(int(ptr))
        assert self.context.set_tensor_address(name, int(ptr)), f'alias bind failed {name}'

    def capture(self):
        self.cu.call('cudaStreamSynchronize', self.stream)
        self.cu.call('cudaStreamBeginCapture', self.stream, C.c_int(1))    # ThreadLocal
        assert self.context.execute_async_v3(stream_handle=self.stream.value), 'capture exec failed'
        g = C.c_void_p()
        self.cu.call('cudaStreamEndCapture', self.stream, C.byref(g))
        ex = C.c_void_p()
        rc = getattr(self.cu.lib, self.cu.graph_instantiate)(C.byref(ex), g, C.c_ulonglong(0))
        if rc != 0:
            msg = self.cu.lib.cudaGetErrorString(rc).decode()
            raise RuntimeError(f'{self.cu.graph_instantiate} rc={rc} ({msg})')
        self.graph, self.graphexec = g, ex
        self.cu.call('cudaStreamSynchronize', self.stream)
        return {'symbol': self.cu.graph_instantiate, 'graph': int(g.value),
                'graph_exec': int(ex.value)}

    def run(self, feeds, wanted, preloaded=()):
        t0 = time.perf_counter()
        used = {}
        for n, arr in feeds.items():
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            self._set_shape(n, arr.shape)
            view = self.host[n][tuple(slice(0, s) for s in arr.shape)]
            np.copyto(view, arr)
            used[n] = arr.nbytes
        for n in list(feeds) + [p for p in preloaded if not self.zerocopy]:
            nb = used.get(n, self.host[n].nbytes)
            self.cu.call('cudaMemcpyAsync', self.device[n], self.host[n].ctypes.data,
                         C.c_size_t(nb), 1, self.stream)
        self.cu.call('cudaStreamSynchronize', self.stream)
        t1 = time.perf_counter()
        self.cu.call('cudaEventRecord', self.begin, self.stream)
        if self.graphexec is not None:
            self.cu.call('cudaGraphLaunch', self.graphexec, self.stream)
        else:
            assert self.context.execute_async_v3(stream_handle=self.stream.value), 'execute failed'
        self.cu.call('cudaEventRecord', self.end, self.stream)
        self.cu.call('cudaEventSynchronize', self.end)
        e = C.c_float()
        self.cu.call('cudaEventElapsedTime', C.byref(e), self.begin, self.end)
        out = {}
        for n in wanted:
            nb = int(np.prod(self.cur[n])) * 4
            self.cu.call('cudaMemcpyAsync', self.host[n].ctypes.data, self.device[n],
                         C.c_size_t(nb), 2, self.stream)
            out[n] = self.host[n].reshape(-1)[: nb // 4].reshape(self.cur[n]).copy()
        self.cu.call('cudaStreamSynchronize', self.stream)
        self.run_cpu = (time.perf_counter() - t0) * 1000.       # host staging + syncs
        self.run_h2d = (t1 - t0) * 1000.
        return out, float(e.value)


# ---------------------------------------------------------------------- geometry / evaluator
def int_box(b):
    """field_core.int_box: the integer box the evaluator restricts AQI to (copy of int8_ap.py)."""
    x1, y1, x2, y2 = [int(round(float(t))) for t in b]
    x1 = max(0, min(639, x1)); y1 = max(0, min(639, y1))
    x2 = max(x1 + 1, min(640, x2)); y2 = max(y1 + 1, min(640, y2))
    return x1, y1, x2, y2


def _bilinear_tables(in_size=320, out_size=640):
    """Source index and weight for every output pixel of
    F.interpolate(mode='bilinear', align_corners=False) mapping in_size -> out_size:
    src = scale*(d+0.5) - 0.5 with scale = in/out, clamped at 0; i0 = floor(src),
    i1 = min(i0+1, in-1), lambda = src - i0. Here in/out = 0.5 exactly, so every value is an
    exact multiple of 0.25 and this reproduces the reference arithmetic bit for bit."""
    d = np.arange(out_size, dtype=np.float32)
    scale = np.float32(in_size) / np.float32(out_size)
    src = scale * (d + np.float32(0.5)) - np.float32(0.5)
    src = np.where(src < 0, np.float32(0.0), src)
    i0 = src.astype(np.int32)
    i1 = np.minimum(i0 + 1, in_size - 1)
    lam = (src - i0.astype(np.float32)).astype(np.float32)
    return i0, i1, lam


_I0, _I1, _LAM = _bilinear_tables(320, 640)
_ONE = np.float32(1.0)


def _upsample_1d(src, a0, a1, lam, axis=1):
    """One separable pass of the bilinear interpolation:
        axis=1 -> dst[i, j] = (1-lam[j])*src[i, a0[j]] + lam[j]*src[i, a1[j]]
        axis=0 -> dst[i, j] = (1-lam[i])*src[a0[i], j] + lam[i]*src[a1[i], j]

    The products and the sum are accumulated in float64 and rounded to float32 once, which is
    how ATen's generic CPU bilinear kernel evaluates them: its accumulator type for float is
    double (accscalar_t), so the reference's own chain rounds once per output element rather
    than once per operation. Plain float32 numpy arithmetic leaves a 1-ulp residue on ~24% of
    pixels. Over 19 million pixels of random canvases this form never disagreed with
    F.interpolate in sign, which is what the masks depend on.
    """
    lam = lam.astype(np.float64)
    if axis == 0:
        a = src[a0, :].astype(np.float64); b = src[a1, :].astype(np.float64)
        lam = lam.reshape(-1, 1)
    else:
        a = src[:, a0].astype(np.float64); b = src[:, a1].astype(np.float64)
        lam = lam.reshape(1, -1)
    return ((1.0 - lam) * a + lam * b).astype(np.float32)


def roi_upsample(z, r0, r1, c0, c1):
    """z (320,320) float32 -> the 640x640 bilinear upsample, rows r0:r1, cols c0:c1.

    Exact in support: output row d reads source rows _I0[d], _I1[d], so the block needs
    [_I0[r0], _I1[r1-1]] -- a range that carries every value the full-canvas interpolation
    would read for those outputs, making the ROI form equal to the full-tensor result rather
    than an approximation of it. Interpolation is separable: along x first, then along y,
    which is the same expression the reference evaluates.
    """
    sy0 = int(_I0[r0]); sy1 = int(_I1[r1 - 1]); sx0 = int(_I0[c0]); sx1 = int(_I1[c1 - 1])
    sub = z[sy0:sy1 + 1, sx0:sx1 + 1]
    t = _upsample_1d(sub, _I0[c0:c1] - sx0, _I1[c0:c1] - sx0, _LAM[c0:c1], axis=1)
    return _upsample_1d(t, _I0[r0:r1] - sy0, _I1[r0:r1] - sy0, _LAM[r0:r1], axis=0)


def rois_for(box):
    """crop_mask's integer rows/columns, and int_box's, both as (r0, r1, c0, c1).

    crop_mask keeps column c iff c >= x1 and c < x2, i.e. ceil(x1) <= c < ceil(x2) for integer
    c, and the same in rows. int_box returns (x1, y1, x2, y2), so it is unpacked in that order
    -- reading it as (y1, x1, y2, x2) silently transposes the AQI window.
    """
    x1, y1, x2, y2 = [float(t) for t in box]
    crop = (max(0, int(math.ceil(y1))), min(640, int(math.ceil(y2))),
            max(0, int(math.ceil(x1))), min(640, int(math.ceil(x2))))
    ix1, iy1, ix2, iy2 = int_box(box)
    return crop, (iy1, iy2, ix1, ix2)


def render_masks(rois, boxes, out):
    """FINAL MASKS into out[:n] (n,640,640) uint8: (upsample > 0) zeroed outside the box.

    The nonzero block is crop_mask's region, NOT the union region the logits were computed
    over: the union can extend one row/column beyond the crop (int_box rounds, crop_mask
    ceils), and writing the union would paint that strip inside the box. The crop block is
    sliced out of the union.
    """
    n = len(boxes)
    out[:n].fill(0)
    for j in range(n):
        (cr0, cr1, cc0, cc1) = rois[j][1]
        ur0, ur1, uc0, uc1 = rois[j][2]
        if cr1 <= cr0 or cc1 <= cc0 or ur1 <= ur0 or uc1 <= uc0:
            continue
        out[j, cr0:cr1, cc0:cc1] = rois[j][0][cr0 - ur0:cr1 - ur0, cc0 - uc0:cc1 - uc0] > 0
    return out[:n]


def rescore(rois, boxes, conf):
    """FINAL SCORES' E[IoU] factor, on the 640-resolution logits inside int_box(det).

    rois[j] is (upsampled logits over the union region, crop_mask box, union region, int_box),
    so the AQI window is int_box's, sliced out of the union region -- the same window the
    harness's field_core evaluates, on the same numbers.
    """
    n = len(boxes)
    q = np.ones(n, np.float32)
    for j in range(n):
        roi = rois[j][0]
        r0, r1, c0, c1 = rois[j][2]
        iy1, iy2, ix1, ix2 = rois[j][3]
        if r1 <= r0 or c1 <= c0 or iy2 <= iy1 or ix2 <= ix1:
            q[j] = 0.
            continue
        z = roi[iy1 - r0:iy2 - r0, ix1 - c0:ix2 - c0]
        M = z > 0
        with np.errstate(over='ignore'):
            p = (1. / (1. + np.exp(-(z / np.float32(1.5))))).astype(np.float32)
        I = float((M * p).sum())
        U = float(M.sum()) + float(((~M) * p).sum())
        q[j] = np.float32(I / max(U, 1e-6))
    return conf * q


def nms(raw, shape, conf_thr, iou, max_det, conf_out=None):
    """Deployment decode + greedy NMS, elementwise identical to torchvision.ops.nms (which the
    harness scores with): same float32 xyxy, same areas, same stable descending sort, and the
    same 'inter / (area_i + area_j - inter)' expression -- no epsilon, because torchvision adds
    none. bench_final5's loop indexed its suppression mask by sorted position while setting it
    by box index; this one keeps a single index space."""
    d = raw[0].T
    score = d[:, 4]
    keep = np.flatnonzero(score > conf_thr)
    if not len(keep):
        return (np.zeros((0, 4), np.float32), np.zeros((0, 32), np.float32),
                np.zeros((0,), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.float32))
    sel = d[keep, :4]
    xyxy = np.empty((len(keep), 4), np.float32)
    xyxy[:, 0] = sel[:, 0] - sel[:, 2] / 2
    xyxy[:, 1] = sel[:, 1] - sel[:, 3] / 2
    xyxy[:, 2] = sel[:, 0] + sel[:, 2] / 2
    xyxy[:, 3] = sel[:, 1] + sel[:, 3] / 2
    sc = score[keep].astype(np.float32)
    order = np.argsort(-sc, kind='stable')
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    alive = np.ones(len(sc), bool)
    picked = []
    with np.errstate(divide='ignore', invalid='ignore'):
        for i in order:
            if not alive[i]:
                continue
            picked.append(int(i))
            if len(picked) >= max_det:
                break
            xx1 = np.maximum(xyxy[i, 0], xyxy[:, 0]); yy1 = np.maximum(xyxy[i, 1], xyxy[:, 1])
            xx2 = np.minimum(xyxy[i, 2], xyxy[:, 2]); yy2 = np.minimum(xyxy[i, 3], xyxy[:, 3])
            w_ = np.clip(xx2 - xx1, 0, None); h_ = np.clip(yy2 - yy1, 0, None)
            inter = w_ * h_
            ov = inter / (areas[i] + areas - inter)
            alive &= ~(ov > iou)                       # 0/0 -> NaN -> not greater -> kept
    sel_i = np.asarray(picked, dtype=int)
    anc = keep[sel_i]
    cf = conf_out.reshape(-1)[anc].astype(np.float32) if conf_out is not None else sc[sel_i]
    return xyxy[sel_i], d[anc, 5:37], sc[sel_i], anc, cf


# ---------------------------------------------------------------------- pipeline
class Pipeline:
    def __init__(self, cu, args):
        self.cu = cu
        self.args = args
        self.levers = args.levers
        self.rescore_on = not args.no_rescore
        self.max_det = args.max_det
        lv = self.levers
        self.model = Eng(args.model_engine, cu, 'model', max_profile={'images': (1, 3, 640, 640)},
                         zerocopy='c' in lv, use_graph='b' in lv)
        assert self.model.cur['images'] == (1, 3, 640, 640), self.model.cur['images']
        self._in_planes = self.model.host['images'][0].reshape(3, -1)
        self._in_ptr = self.model.host['images'].ctypes.data
        self.compose = Eng(args.compose_engine, cu, 'compose', profile={'coef': (10, 32)},
                           max_profile={'coef': (self.max_det, 32)}, prealloc='a' in lv)
        # scratch, allocated once, so the timed loop allocates nothing
        self.masks = np.empty((self.max_det, 640, 640), np.uint8)
        self.warm_shapes = None

    def prewarm(self):
        """(lever a only) exercise the largest and smallest n once, before the timed loop, so
        TensorRT's own per-shape activation memory is already sized and the loop never pays a
        reallocation. Without the lever bench_final5 reallocates inside the loop instead."""
        if 'a' not in self.levers:
            return None
        c = np.zeros((self.max_det, 32), np.float32)
        self.compose.alias('proto', self.model.device['proto'].value)
        self.compose.run({'coef': c}, ['masks'])
        self.compose.run({'coef': c[:1]}, ['masks'])
        return {'prewarmed_shapes': [[self.max_det, 32], [1, 32]]}

    def warmup(self, frames, k):
        for f in frames[:max(k, 0)]:
            self.once(f)

    def once(self, image):
        a = self.args
        st = {}
        t0 = time.perf_counter()
        letterbox_into(image, self._in_planes)
        assert self.model.host['images'].ctypes.data == self._in_ptr, 'input buffer reallocated'
        st['pre'] = time.perf_counter() - t0

        t1 = time.perf_counter()
        o, t_model = self.model.run({}, ['raw', 'quality', 'conf'], preloaded=('images',))
        st['model'] = t_model
        st['model_host'] = self.model.run_cpu
        st['model_h2d'] = self.model.run_h2d
        t2 = time.perf_counter()

        boxes, coef, score, anc, conf = nms(o['raw'], image.shape[:2], a.conf, a.iou,
                                            self.max_det, o['conf'])
        st['nms'] = time.perf_counter() - t2
        n = len(boxes)
        st['compose'] = st['compose_host'] = 0.
        st['masks'] = st['rescore'] = 0.
        self.anchors = anc
        if n == 0:
            return 0, st, None, None

        t3 = time.perf_counter()
        self.compose.alias('proto', self.model.device['proto'].value)
        cm, t_comp = self.compose.run({'coef': coef}, ['masks'])
        st['compose'] = t_comp
        st['compose_host'] = self.compose.run_cpu
        z320 = cm['masks']

        t4 = time.perf_counter()
        rois = []
        for j in range(n):
            (cr0, cr1, cc0, cc1), ib = rois_for(boxes[j])
            iy1, iy2, ix1, ix2 = ib
            r0, r1 = min(cr0, iy1), max(cr1, iy2)
            c0, c1 = min(cc0, ix1), max(cc1, ix2)
            if r1 <= r0 or c1 <= c0:
                rois.append((np.zeros((0, 0), np.float32), (cr0, cr1, cc0, cc1), (0, 0, 0, 0), ib))
                continue
            roi = roi_upsample(z320[j], r0, r1, c0, c1)
            rois.append((roi, (cr0, cr1, cc0, cc1), (r0, r1, c0, c1), ib))
        masks = render_masks(rois, boxes, self.masks)
        st['masks'] = time.perf_counter() - t4

        t5 = time.perf_counter()
        finals = rescore(rois, boxes, conf) if self.rescore_on else score
        st['rescore'] = time.perf_counter() - t5
        return n, st, masks, finals


def config_id(args):
    return dict(levers=''.join(sorted(args.levers)), rescore=(not args.no_rescore), conf=args.conf,
                iou=args.iou, max_det=args.max_det, model_engine=str(args.model_engine),
                compose_engine=str(args.compose_engine), images=str(args.images))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_shim_log():
    p = os.environ.get('FINAL_MALLOC_LOG')
    if not p or not os.path.exists(p):
        return {'enabled': False}
    lines = pathlib.Path(p).read_text().splitlines()
    counts = {}
    for ln in lines:
        if ln.startswith('MARK '):
            continue
        counts[ln.split()[0]] = counts.get(ln.split()[0], 0) + 1
    return {'enabled': True, 'counts': counts, 'lines': len(lines)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', default=os.environ.get('CRISPMASK_JETSON_IMAGES', './data/jetson_images'))
    ap.add_argument('--model-engine', default=str(R / 'final_fp16.engine'))
    ap.add_argument('--compose-engine', default=str(R / 'final_compose.engine'))
    ap.add_argument('--levers', default='')
    ap.add_argument('--warmup', type=int, default=40)
    ap.add_argument('--iters', type=int, default=800)
    ap.add_argument('--min-seconds', type=float, default=40.0)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.7)
    ap.add_argument('--max-det', type=int, default=300)
    ap.add_argument('--no-rescore', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--mode', choices=['timed', 'dump'], default='timed')
    ap.add_argument('--verify-images', type=int, default=20)
    ap.add_argument('--out', default='')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    args.levers = ''.join(sorted(set(args.levers) - set(' ,')))

    imgs = sorted(pathlib.Path(args.images).glob('*.jpg'))
    if args.limit:
        imgs = imgs[:args.limit]
    assert imgs, f'no images in {args.images}'
    frames = [f for f in (cv2.imread(str(p)) for p in imgs) if f is not None]
    for f in frames:
        assert f.shape == (640, 640, 3), f.shape

    cu = get_cu()
    pipe = Pipeline(cu, args)
    prewarm = pipe.prewarm()
    gpu = pathlib.Path('/sys/devices/platform/gpu.0/devfreq/17000000.gpu')
    clocks = {'cur_freq': int((gpu / 'cur_freq').read_text()),
              'max_freq': int((gpu / 'max_freq').read_text())}
    try:
        dev = pathlib.Path('/proc/device-tree/model').read_bytes().decode(errors='replace').strip('\x00')
    except Exception:
        dev = 'unknown'

    graph_info = None
    if 'b' in args.levers:
        # one warm-up enqueue first: TensorRT allocates and caches its kernels on the first
        # execute, and an allocation may not happen inside a capture.
        pipe.warmup(frames, 3)
        graph_info = pipe.model.capture()
        assert pipe.model.graphexec is not None, 'graph capture produced no executable' 

    if args.mode == 'dump':
        pipe.warmup(frames, min(5, len(frames)))
        out = {'config': config_id(args), 'device': dev, 'clocks': clocks,
               'levers': args.levers, 'rescore': not args.no_rescore,
               'model_engine_sha256': sha256_file(args.model_engine), 'images': []}
        for k in range(args.verify_images):
            f = frames[k % len(frames)]
            cnt, st, masks, finals = pipe.once(f)
            rec = {'i': k, 'n': int(cnt), 'anchors': [int(x) for x in getattr(pipe, 'anchors', [])]}
            if cnt:
                rec['masks_sha256'] = hashlib.sha256(np.ascontiguousarray(masks).tobytes()).hexdigest()
                rec['mask_sum'] = int(masks.sum())
                rec['scores'] = [float(x) for x in finals]
                rec['scores_repr'] = [np.float32(x).tobytes().hex() for x in finals]
            out['images'].append(rec)
        dest = args.out or str(R / f'final_dump_{args.levers or "none"}_{"rs" if not args.no_rescore else "nors"}.json')
        pathlib.Path(dest).write_text(json.dumps(out, indent=1))
        print(json.dumps({'mode': 'dump', 'config': config_id(args), 'clocks': clocks,
                          'graph': graph_info, 'zero_copy': pipe.model.zero_copy_info,
                          'wrote': dest}, indent=1), flush=True)
        print('DUMP_DONE', flush=True)
        return

    pipe.warmup(frames, args.warmup)

    _SEC = ('pre', 'nms', 'masks', 'rescore')
    _MS = ('model', 'compose')
    lat, counts, stages = [], [], {}
    free_before = cu.meminfo()
    log_before = len(cu.alloc_log)
    m_before = (cu.malloc_calls, cu.free_calls)
    t_before = len(pipe.model.trt_alloc.calls)
    tc_before = len(pipe.compose.trt_alloc.calls)
    start = time.perf_counter(); k = 0
    while len(lat) < args.iters or (time.perf_counter() - start) < args.min_seconds:
        f = frames[k % len(frames)]; k += 1
        t0 = time.perf_counter()
        n, st, masks, finals = pipe.once(f)
        loop_ms = (time.perf_counter() - t0) * 1000.
        acc = {kk: float(st.get(kk, 0.)) * (1000. if kk in _SEC else 1.) for kk in _SEC + _MS}
        acc['model_host'] = pipe.model.run_cpu
        acc['model_h2d'] = pipe.model.run_h2d
        acc['compose_host'] = pipe.compose.run_cpu
        acc['loop_total'] = loop_ms
        acc['unattributed'] = loop_ms - sum(acc[kk] for kk in _SEC + _MS)
        for kk, vv in acc.items():
            stages.setdefault(kk, []).append(vv)
        lat.append(loop_ms); counts.append(n)
        if k > 200000:
            break
    free_after = cu.meminfo()
    m_after = (cu.malloc_calls, cu.free_calls)

    lat = np.array(lat); counts = np.array(counts)
    res = {
        'tag': args.tag or (args.levers or 'none') + ('' if not args.no_rescore else '_nors'),
        'config': config_id(args), 'device': dev, 'trt': trt.__version__, 'numpy': np.__version__,
        'images': len(frames), 'n': len(lat), 'clocks': clocks,
        'clocks_verified': clocks['cur_freq'] == clocks['max_freq'],
        'engines': {'model': args.model_engine, 'compose': args.compose_engine},
        'engine_sha256': {'model': sha256_file(args.model_engine),
                          'compose': sha256_file(args.compose_engine)},
        'mean_ms': float(lat.mean()), 'median_ms': float(np.median(lat)),
        'p95_ms': float(np.percentile(lat, 95)), 'fps': float(1000. / lat.mean()),
        'min_ms': float(lat.min()), 'max_ms': float(lat.max()),
        'det_median': int(np.median(counts)), 'det_mean': float(counts.mean()),
        'stage_ms_mean': {kk: float(np.mean(vv)) for kk, vv in stages.items() if vv},
        'gpu_ms_mean': {'model': float(np.mean(stages['model'])),
                        'compose': float(np.mean(stages['compose']))},
        'prewarm': prewarm, 'graph': graph_info,
        'zero_copy': pipe.model.zero_copy_info,
        'allocations': {
            'wrapper_cudaMalloc_in_loop': m_after[0] - m_before[0],
            'wrapper_cudaFree_in_loop': m_after[1] - m_before[1],
            'wrapper_calls_total': {'malloc': m_after[0], 'free': m_after[1]},
            'trt_model_alloc_calls_in_loop': len(pipe.model.trt_alloc.calls) - t_before,
            'trt_compose_alloc_calls_in_loop': len(pipe.compose.trt_alloc.calls) - tc_before,
            'trt_model_alloc_calls_total': len(pipe.model.trt_alloc.calls),
            'trt_compose_alloc_calls_total': len(pipe.compose.trt_alloc.calls),
            'trt_model_calls_in_loop': pipe.model.trt_alloc.calls[t_before:],
            'trt_compose_calls_in_loop': pipe.compose.trt_alloc.calls[tc_before:],
            'wrapper_calls_in_loop': cu.alloc_log[log_before:],
            'device_free_bytes_before': free_before, 'device_free_bytes_after': free_after,
            'shim': read_shim_log(),
        },
    }
    print(f"{dev}: levers='{args.levers or 'none'}' rescore={res['config']['rescore']} n={len(lat)} "
          f"mean {res['mean_ms']:.3f} median {res['median_ms']:.3f} p95 {res['p95_ms']:.3f} "
          f"fps {res['fps']:.2f} det_median {res['det_median']}", flush=True)
    print(json.dumps({k: res[k] for k in ('mean_ms', 'median_ms', 'p95_ms', 'fps',
                                          'stage_ms_mean', 'allocations', 'graph',
                                          'zero_copy', 'clocks_verified')}, indent=1), flush=True)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(res, indent=2))
    print('BENCH6_DONE', flush=True)


if __name__ == '__main__':
    main()
