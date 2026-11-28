// Minimal stand-in for the CUDA runtime header. The TensorRT runtime headers only
// need the stream/event handle types; all CUDA calls go through the driver API
// (cudarc) on the Rust side, and TensorRT itself loads the driver on its own.
#pragma once
struct CUstream_st;
struct CUevent_st;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
