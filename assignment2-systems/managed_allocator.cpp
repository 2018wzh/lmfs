#include <cstddef>
#include <sys/types.h>

extern "C" {
int cudaGetDevice(int* device);
int cudaSetDevice(int device);
int cudaMallocManaged(void** ptr, std::size_t size, unsigned int flags);
int cudaFree(void* ptr);
int cudaMemPrefetchAsync(const void* ptr, std::size_t count, int dst, void* stream);
int cudaMemAdvise(const void* ptr, std::size_t count, int advice, int device);

void* managed_malloc(ssize_t size, int device, void*) noexcept {
    if (size <= 0) return nullptr;
    int prev = -1;
    cudaGetDevice(&prev);
    if (prev != device) cudaSetDevice(device);

    void* ptr = nullptr;
    int err = cudaMallocManaged(&ptr, static_cast<std::size_t>(size), 1u);

    if (prev != device) cudaSetDevice(prev);
    return err == 0 ? ptr : nullptr;
}

void managed_free(void* ptr, ssize_t, int device, void*) noexcept {
    if (!ptr) return;
    int prev = -1;
    cudaGetDevice(&prev);
    if (prev != device) cudaSetDevice(device);
    cudaFree(ptr);
    if (prev != device) cudaSetDevice(prev);
}

int managed_prefetch(const void* ptr, std::size_t size, int dst, void* stream) noexcept {
    return cudaMemPrefetchAsync(ptr, size, dst, stream);
}

int managed_advise(const void* ptr, std::size_t size, int advice, int dst) noexcept {
    return cudaMemAdvise(ptr, size, advice, dst);
}
}
