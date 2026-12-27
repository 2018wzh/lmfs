# Worker 15 | 2026-12-25 CST
**CAN_USE_H800: YES** on lmfs-ass4-wzhgjz with /ai/lmfs2026/env/a1/bin/python.
- Torch 2.11.0+cu128, CUDA available=True, device_count=4, device 0 NVIDIA H800 PCIe.
- GPU 0 FP32 256×256 ones matmul passed. All 65,536 outputs verified as 256 on CPU.
- PyTorch peak reserved 2 MiB (allocator capped at 64 MB, driver overhead unmeasured).
- First a1 attempt timed out at 30 s. CPU-created input copied to GPU succeeded on follow-up.
- /usr/bin/python3 Torch 1.13.1+cu117 warns sm_90 unsupported. Initial command timed out at 45 s.
- vLLM absent in both environments. Neither uv nor conda on default PATH. Shared uv under /ai/lmfs2026/env.
- Cgroup quota 64 CPUs, RAM 256 GiB. ulimit open files 1024, memlock 64 KiB, stack 8192 KiB, CPU time and virtual memory unlimited.
- L40-via-wzh110 (one attempt): Command timeout after 25 seconds. No RAM/GPU data. OOM recovery unknown.
