"""FP8 e4m3 in compute kernels (doc/14, QSA step 4-1 probe): unpack FP8 to fp32 dest and pack bf16 tiles,
from tile-ordered bytes (copy_tile) and from row-major rows (tilize_block, 32 rows x 256 columns per block).
kernels/fp8_probe_*.cpp; the FP8 data is torch's e4m3 bytes in a uint8 row-major tensor (1024-byte pages).
  python scripts/qwen4_fp8_probe.py [copy,copy32,tilize,tilize32,tilize_bf16start,copy_bf16start,pack]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
import os
import sys
import torch, ttnn

KDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels")
FP8 = ttnn.DataType.FP8_E4M3
dev = ttnn.open_device(device_id=0, l1_small_size=24576)


def tiles(X):  # [R, C] -> [ntiles, 1024] in tile order (row tiles, col tiles, faces)
    R, C = X.shape
    X = X.reshape(R // 32, 2, 16, C // 32, 2, 16)
    return X.permute(0, 3, 1, 4, 2, 5).reshape(-1, 1024).contiguous()


def run(raw, N, mode, unpack_fp32=True):
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    if mode == 2:  # raw: bf16 [32, N*32] -> FP8 tiles
        inp = ttnn.from_torch(raw, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        out = ttnn.from_torch(torch.zeros(N, 1024, dtype=torch.uint8), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=dev)
        fi, pi, fo, po = ttnn.bfloat16, 2048, FP8, 1024
    else:
        inp = ttnn.from_torch(raw.view(-1, 1024), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        out = ttnn.from_torch(torch.zeros(32, N * 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        fi, pi, fo, po = FP8, 1024, ttnn.bfloat16, 2048
    cbs = [ttnn.CBDescriptor(total_size=16 * pi, core_ranges=core, format_descriptors=[
               ttnn.CBFormatDescriptor(buffer_index=0, data_format=fi, page_size=pi)]),
           ttnn.CBDescriptor(total_size=8 * po, core_ranges=core, format_descriptors=[
               ttnn.CBFormatDescriptor(buffer_index=16, data_format=fo, page_size=po)]),
           ttnn.CBDescriptor(total_size=2048, core_ranges=core, format_descriptors=[  # bf16 CBs for MODE >= 3
               ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=2048)]),
           ttnn.CBDescriptor(total_size=2048, core_ranges=core, format_descriptors=[
               ttnn.CBFormatDescriptor(buffer_index=17, data_format=ttnn.bfloat16, page_size=2048)])]
    cc = ttnn.ComputeConfigDescriptor()
    cc.fp32_dest_acc_en = True
    if unpack_fp32 and mode != 2:
        m = [ttnn.UnpackToDestMode.Default] * 64
        m[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = m
    K = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core, compile_time_args=ct, runtime_args=[((0, 0), rt)], config=cfg)
    prog = ttnn.ProgramDescriptor(kernels=[
        K("fp8_probe_reader.cpp", [N, pi] + ttnn.TensorAccessorArgs(inp).get_compile_time_args(), [inp.buffer_address()],
          ttnn.ReaderConfigDescriptor()),
        K("fp8_probe_writer.cpp", [N, po] + ttnn.TensorAccessorArgs(out).get_compile_time_args(), [out.buffer_address()],
          ttnn.WriterConfigDescriptor()),
        K("fp8_probe_compute.cpp", [N, mode], [], cc)], cbs=cbs)
    ttnn.generic_op([inp, out], prog)
    if mode == 2:
        return ttnn.to_torch(out)
    return ttnn.to_torch(out).float()


def run2(Xb, N):
    return run(Xb, N, 2).to(torch.uint8).contiguous()


try:
    torch.manual_seed(0)
    X = torch.randn(32, 1024) * 3
    X[0, :8] = torch.tensor([0.0, -0.0, 448.0, -448.0, 1e-3, 2 ** -9, 300.0, -0.017])
    ref = X.to(torch.float8_e4m3fn).float().bfloat16().float()
    u8 = lambda Y: Y.to(torch.float8_e4m3fn).view(torch.uint8)
    N = 32  # 32 x 1024 -> 32 tiles
    rows = torch.cat([X[:, b * 256:(b + 1) * 256] for b in range(4)], 0)  # [128, 256] row-major, block-major
    which = sys.argv[1] if len(sys.argv) > 1 else "copy,tilize,pack"
    for name in which.split(","):
        if name == "pack":  # bf16 -> FP8 tiles, bytes vs torch's e4m3 (round to nearest even)
            Xb = X.bfloat16().float()
            Xb[1, :6] = torch.tensor([1.0625, 1.1875, 500.0, 2 ** -8, 0.0137, 1e-4])  # ties, overflow, subnormals
            g8 = run2(Xb, N).view(torch.float8_e4m3fn).float()
            r8 = tiles(Xb).clamp(-448, 448).to(torch.float8_e4m3fn).float()
            diff = g8 != r8
            print(f"pack bf16->FP8: {diff.sum().item()} of {diff.numel()} bytes differ from torch RNE", flush=True)
            continue
        mode, unpack_fp32 = {"copy": (0, False), "copy32": (0, True), "tilize": (1, False), "tilize32": (1, True),
                             "tilize_bf16start": (3, False), "tilize_reconf": (6, False), "copy_bf16start": (5, False)}[name]
        src = rows if mode in (1, 3, 6) else tiles(X)
        got = run(u8(src), N, mode, unpack_fp32)
        print(f"{name}: max |err| vs e4m3->bf16 {(got - ref).abs().max():.4g}  first {got[0, :8].tolist()}",
              flush=True)
finally:
    ttnn.close_device(dev)
