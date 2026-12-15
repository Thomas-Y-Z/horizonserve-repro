// Green Context helpers for the HorizonServe SM ladder.
// green_query(): total SM count / min partition / alignment.
// green_stream_create(): one Green Context with `requested_sms` SMs + a non-blocking stream.
#include <cuda.h>
#include <stddef.h>

int green_query(int ordinal, unsigned int *total_sms, unsigned int *min_count, unsigned int *align) {
    CUdevice device;
    CUdevResource all;
    CUresult result;
    if ((result = cuInit(0)) != CUDA_SUCCESS) return result;
    if ((result = cuDeviceGet(&device, ordinal)) != CUDA_SUCCESS) return result;
    if ((result = cuDeviceGetDevResource(device, &all, CU_DEV_RESOURCE_TYPE_SM)) != CUDA_SUCCESS) return result;
    *total_sms = all.sm.smCount;
#if CUDA_VERSION >= 12080
    *min_count = 0; *align = 0;
#else
    *min_count = 0; *align = 0;
#endif
    return CUDA_SUCCESS;
}

int green_stream_create(int ordinal, unsigned int requested_sms, CUgreenCtx *context,
                        CUstream *stream, unsigned int *actual_sms) {
    CUdevice device;
    CUdevResource all, subset, remaining;
    CUdevResourceDesc description;
    unsigned int groups = 1;
    CUresult result;
#define CHECK(call) do { result = (call); if (result != CUDA_SUCCESS) return result; } while (0)
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&device, ordinal));
    CHECK(cuDeviceGetDevResource(device, &all, CU_DEV_RESOURCE_TYPE_SM));
    CHECK(cuDevSmResourceSplitByCount(&subset, &groups, &all, &remaining, 0, requested_sms));
    if (groups != 1) return CUDA_ERROR_INVALID_VALUE;
    CHECK(cuDevResourceGenerateDesc(&description, &subset, 1));
    CHECK(cuGreenCtxCreate(context, description, device, CU_GREEN_CTX_DEFAULT_STREAM));
    result = cuGreenCtxStreamCreate(stream, *context, CU_STREAM_NON_BLOCKING, 0);
    if (result != CUDA_SUCCESS) {
        cuGreenCtxDestroy(*context);
        *context = NULL;
        return result;
    }
    CHECK(cuGreenCtxGetDevResource(*context, &subset, CU_DEV_RESOURCE_TYPE_SM));
    *actual_sms = subset.sm.smCount;
    return CUDA_SUCCESS;
#undef CHECK
}
