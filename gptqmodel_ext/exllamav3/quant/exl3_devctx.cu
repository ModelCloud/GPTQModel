#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "exl3_devctx.cuh"
#include "../util.h"
#include "../util.cuh"

DevCtx::DevCtx()
{
    for (int d = 0; d < MAX_DEVICES; ++d)
        num_sms[d].store(0, std::memory_order_relaxed);
}

DevCtx& DevCtx::instance()
{
    static DevCtx ctx;
    return ctx;
}

// Called on every kernel launch, so the cached value is read without the mutex.
// The mutex only serializes the first query per device.
int DevCtx::get_num_sms(int device)
{
    TORCH_CHECK(device >= 0 && device < MAX_DEVICES,
                "EXL3 device ordinal ", device, " exceeds MAX_DEVICES=", MAX_DEVICES);
    const int cached = num_sms[device].load(std::memory_order_acquire);
    if (cached > 0) return cached;

    std::lock_guard<std::mutex> lock(mtx);
    int count = num_sms[device].load(std::memory_order_relaxed);
    if (count > 0) return count;
    cuda_check(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
    num_sms[device].store(count, std::memory_order_release);
    return count;
}

int DevCtx::get_cc(int device)
{
    TORCH_CHECK(device >= 0 && device < MAX_DEVICES,
                "EXL3 device ordinal ", device, " exceeds MAX_DEVICES=", MAX_DEVICES);
    std::lock_guard<std::mutex> lock(mtx);
    if (!cc[device])
    {
        cudaDeviceProp prop;
        cuda_check(cudaGetDeviceProperties(&prop, device));
        if (prop.major >= 10) cc[device] = CC_BLACKWELL;
        else if (prop.major >= 9) cc[device] = CC_HOPPER;
        else if (prop.major >= 8 && prop.minor >= 9) cc[device] = CC_ADA;
        else if (prop.major >= 8) cc[device] = CC_AMPERE;
        else cc[device] = CC_OLD;
    }
    return cc[device];
}

int g_get_cc(int device)
{
    return DevCtx::instance().get_cc(device);
}

int g_get_num_sms(int device)
{
    return DevCtx::instance().get_num_sms(device);
}

void prepare_ctx(int device)
{
    DevCtx::instance().get_num_sms(device);
    DevCtx::instance().get_cc(device);
}
