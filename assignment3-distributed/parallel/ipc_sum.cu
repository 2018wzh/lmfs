#include <cuda_runtime.h>
#include <cstdint>
#include <new>

namespace {
constexpr size_t Capacity = 32u << 20;
constexpr int Slots = 2;
struct Slot {
    float *local = nullptr, *remote = nullptr;
    cudaEvent_t ready = nullptr, remote_ready = nullptr, done = nullptr;
    bool read_started = false;
};
struct Context { Slot slot[Slots]; };
static_assert(sizeof(cudaIpcMemHandle_t) == 64 && sizeof(cudaIpcEventHandle_t) == 64);

__global__ void peer_sum(const float *rank0, const float *rank1, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = rank0[i] + rank1[i];
}

void drop_local(Context *ctx) {
    for (auto &s : ctx->slot) {
        if (s.done) cudaEventDestroy(s.done);
        if (s.ready) cudaEventDestroy(s.ready);
        if (s.local) cudaFree(s.local);
    }
    delete ctx;
}
}

extern "C" {
const char *a3_ipc_error(int error) { return cudaGetErrorString(cudaError_t(error)); }

int a3_ipc_capable(int local, int peer, char *bus, int len) {
    int can = 0;
    auto err = cudaDeviceCanAccessPeer(&can, local, peer);
    if (err != cudaSuccess) return err;
    if (!can) return cudaErrorPeerAccessUnsupported;
    return cudaDeviceGetPCIBusId(bus, len, local);
}

int a3_ipc_create(void **result, void *handles) {
    auto *ctx = new (std::nothrow) Context;
    if (!ctx) return cudaErrorMemoryAllocation;
    auto *bytes = static_cast<char *>(handles);
    cudaError_t err;
    for (int i=0; i<Slots; ++i) {
        auto &s = ctx->slot[i];
        cudaIpcMemHandle_t mem{};
        cudaIpcEventHandle_t event{};
        if ((err = cudaMalloc(&s.local, Capacity)) != cudaSuccess ||
            (err = cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming | cudaEventInterprocess)) != cudaSuccess ||
            (err = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming)) != cudaSuccess ||
            (err = cudaIpcGetMemHandle(&mem, s.local)) != cudaSuccess ||
            (err = cudaIpcGetEventHandle(&event, s.ready)) != cudaSuccess) {
            drop_local(ctx);
            return err;
        }
        __builtin_memcpy(bytes + i*128, &mem, 64);
        __builtin_memcpy(bytes + i*128 + 64, &event, 64);
    }
    *result = ctx;
    return cudaSuccess;
}

int a3_ipc_open(void *ptr, const void *handles) {
    auto &slots = static_cast<Context *>(ptr)->slot;
    auto *bytes = static_cast<const char *>(handles);
    for (int i=0; i<Slots; ++i) {
        cudaIpcMemHandle_t mem;
        cudaIpcEventHandle_t event;
        __builtin_memcpy(&mem, bytes + i*128, 64);
        __builtin_memcpy(&event, bytes + i*128 + 64, 64);
        auto err = cudaIpcOpenMemHandle(reinterpret_cast<void **>(&slots[i].remote), mem, cudaIpcMemLazyEnablePeerAccess);
        if (err != cudaSuccess) return err;
        err = cudaIpcOpenEventHandle(&slots[i].remote_ready, event);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

int a3_ipc_publish(void *ptr, int slot, const void *input, int n, void *stream) {
    auto &s = static_cast<Context *>(ptr)->slot[slot];
    auto cs = static_cast<cudaStream_t>(stream);
    if (n <= 0 || size_t(n) > Capacity / sizeof(float)) return cudaErrorInvalidValue;
    auto err = cudaMemcpyAsync(s.local, input, n*sizeof(float), cudaMemcpyDeviceToDevice, cs);
    return err == cudaSuccess ? cudaEventRecord(s.ready, cs) : err;
}

int a3_ipc_read(void *ptr, int slot, int rank, void *out, int n, void *stream) {
    auto &s = static_cast<Context *>(ptr)->slot[slot];
    auto cs = static_cast<cudaStream_t>(stream);
    auto err = cudaStreamWaitEvent(cs, s.remote_ready);
    if (err != cudaSuccess) return err;
    const float *rank0 = rank == 0 ? s.local : s.remote;
    const float *rank1 = rank == 0 ? s.remote : s.local;
    peer_sum<<<(n + 255)/256, 256, 0, cs>>>(rank0, rank1, static_cast<float *>(out), n);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    s.read_started = true;
    return cudaEventRecord(s.done, cs);
}

int a3_ipc_wait(void *ptr, int slot) {
    auto &s = static_cast<Context *>(ptr)->slot[slot];
    return s.read_started ? cudaEventSynchronize(s.done) : cudaSuccess;
}

int a3_ipc_close(void *ptr) {
    auto &slots = static_cast<Context *>(ptr)->slot;
    cudaError_t first = cudaSuccess;
    for (auto &s : slots) {
        if (s.remote_ready) {
            auto err = cudaEventDestroy(s.remote_ready);
            if (first == cudaSuccess) first = err;
        }
        if (s.remote) {
            auto err = cudaIpcCloseMemHandle(s.remote);
            if (first == cudaSuccess) first = err;
        }
        s.remote_ready = nullptr;
        s.remote = nullptr;
    }
    return first;
}

void a3_ipc_free(void *ptr) { drop_local(static_cast<Context *>(ptr)); }
}
