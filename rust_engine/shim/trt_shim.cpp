// Thin C ABI over the TensorRT 11 runtime so Rust can drive serialized plans.
// nvinfer_11.dll is loaded at run time (no import library, no CUDA toolkit needed).
#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "NvInferRuntime.h"

using namespace nvinfer1;

namespace {

class Logger final : public ILogger {
public:
    int level = static_cast<int>(Severity::kWARNING);
    void log(Severity severity, AsciiChar const* msg) noexcept override {
        if (static_cast<int>(severity) <= level) {
            std::fprintf(stderr, "[trt] %s\n", msg);
        }
    }
};

Logger g_logger;
HMODULE g_lib = nullptr;
IRuntime* g_runtime = nullptr;
thread_local std::string g_error;

struct Engine {
    ICudaEngine* engine = nullptr;
    IExecutionContext* context = nullptr;
    std::vector<std::string> names;
};

int fail(std::string message) {
    g_error = std::move(message);
    return -1;
}

}  // namespace

extern "C" {

const char* trt_last_error() { return g_error.c_str(); }

// Load nvinfer_11.dll from `dll_path` and create the process-wide runtime.
int trt_init(const wchar_t* dll_path, int log_level) {
    if (g_runtime != nullptr) return 0;
    g_logger.level = log_level;
    // TensorRT loads its builder resources (nvinfer_builder_resource_*.dll) by name at run time:
    // put its folder on the DLL search path, as Python's tensorrt package does (os.add_dll_directory)
    {
        std::wstring dir(dll_path);
        auto cut = dir.find_last_of(L"\/");
        if (cut != std::wstring::npos) {
            dir.resize(cut);
            SetDllDirectoryW(dir.c_str());
            AddDllDirectory(dir.c_str());  // for LoadLibraryEx(LOAD_LIBRARY_SEARCH_*) inside TensorRT
        }
    }
    g_lib = LoadLibraryExW(dll_path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (g_lib == nullptr) return fail("LoadLibrary(nvinfer) failed: " + std::to_string(GetLastError()));
    using CreateFn = void* (*)(void*, int32_t);
    auto create = reinterpret_cast<CreateFn>(GetProcAddress(g_lib, "createInferRuntime_INTERNAL"));
    if (create == nullptr) return fail("createInferRuntime_INTERNAL not found");
    g_runtime = static_cast<IRuntime*>(create(&g_logger, NV_TENSORRT_VERSION));
    if (g_runtime == nullptr) return fail("createInferRuntime failed (version mismatch?)");
    return 0;
}

// user_managed: 1 = the caller provides scratch memory per shape (smallest VRAM).
void* trt_engine_load(const void* data, size_t size, int user_managed) {
    if (g_runtime == nullptr) { fail("trt_init not called"); return nullptr; }
    auto* e = new Engine();
    e->engine = g_runtime->deserializeCudaEngine(data, size);
    if (e->engine == nullptr) { delete e; fail("deserializeCudaEngine failed"); return nullptr; }
    e->context = e->engine->createExecutionContext(
        user_managed ? ExecutionContextAllocationStrategy::kUSER_MANAGED
                     : ExecutionContextAllocationStrategy::kSTATIC);
    if (e->context == nullptr) { delete e->engine; delete e; fail("createExecutionContext failed"); return nullptr; }
    int32_t n = e->engine->getNbIOTensors();
    for (int32_t i = 0; i < n; ++i) e->names.emplace_back(e->engine->getIOTensorName(i));
    return e;
}

void trt_engine_free(void* handle) {
    auto* e = static_cast<Engine*>(handle);
    if (e == nullptr) return;
    delete e->context;
    delete e->engine;
    delete e;
}

int trt_num_io(void* handle) { return static_cast<int>(static_cast<Engine*>(handle)->names.size()); }

const char* trt_io_name(void* handle, int index) {
    auto* e = static_cast<Engine*>(handle);
    if (index < 0 || index >= static_cast<int>(e->names.size())) return nullptr;
    return e->names[index].c_str();
}

int trt_io_is_input(void* handle, const char* name) {
    auto* e = static_cast<Engine*>(handle);
    return e->engine->getTensorIOMode(name) == TensorIOMode::kINPUT ? 1 : 0;
}

// DataType enum value (kFLOAT=0, kHALF=1, kINT8=2, kINT32=3, kBOOL=4, kUINT8=5, kFP8=6, kBF16=7, kINT64=8, ...).
int trt_io_dtype(void* handle, const char* name) {
    return static_cast<int>(static_cast<Engine*>(handle)->engine->getTensorDataType(name));
}

static int write_dims(Dims const& d, int64_t* out, int cap) {
    if (d.nbDims < 0) return -1;
    for (int i = 0; i < d.nbDims && i < cap; ++i) out[i] = d.d[i];
    return d.nbDims;
}

// which: 0 = min, 1 = opt, 2 = max (profile 0). Returns the rank or -1.
int trt_profile_shape(void* handle, const char* name, int which, int64_t* dims, int cap) {
    auto* e = static_cast<Engine*>(handle);
    auto sel = which == 0 ? OptProfileSelector::kMIN : which == 1 ? OptProfileSelector::kOPT : OptProfileSelector::kMAX;
    return write_dims(e->engine->getProfileShape(name, 0, sel), dims, cap);
}

int trt_engine_shape(void* handle, const char* name, int64_t* dims, int cap) {
    return write_dims(static_cast<Engine*>(handle)->engine->getTensorShape(name), dims, cap);
}

int trt_set_input_shape(void* handle, const char* name, const int64_t* dims, int rank) {
    Dims d{};
    d.nbDims = rank;
    for (int i = 0; i < rank; ++i) d.d[i] = dims[i];
    if (!static_cast<Engine*>(handle)->context->setInputShape(name, d)) {
        return fail(std::string("setInputShape failed for ") + name);
    }
    return 0;
}

int trt_context_shape(void* handle, const char* name, int64_t* dims, int cap) {
    return write_dims(static_cast<Engine*>(handle)->context->getTensorShape(name), dims, cap);
}

int trt_set_address(void* handle, const char* name, uint64_t ptr) {
    if (!static_cast<Engine*>(handle)->context->setTensorAddress(name, reinterpret_cast<void*>(ptr))) {
        return fail(std::string("setTensorAddress failed for ") + name);
    }
    return 0;
}

// Scratch bytes needed for the shapes currently set (USER_MANAGED contexts).
int64_t trt_scratch_for_shapes(void* handle) {
    return static_cast<int64_t>(static_cast<Engine*>(handle)->context->updateDeviceMemorySizeForShapes());
}

void trt_set_scratch(void* handle, uint64_t ptr, int64_t size) {
    static_cast<Engine*>(handle)->context->setDeviceMemoryV2(reinterpret_cast<void*>(ptr), size);
}

int64_t trt_engine_scratch_max(void* handle) {
    return static_cast<int64_t>(static_cast<Engine*>(handle)->engine->getDeviceMemorySizeV2());
}

int trt_enqueue(void* handle, uint64_t stream) {
    if (!static_cast<Engine*>(handle)->context->enqueueV3(reinterpret_cast<cudaStream_t>(stream))) {
        return fail("enqueueV3 failed");
    }
    return 0;
}

}  // extern "C"

// ---------------------------------------------------------------- building plans from ONNX
// So a user's PC can make its own (GPU-specific) plans from shipped ONNX files without PyTorch.
#include "NvInfer.h"
#include "NvOnnxParser.h"

namespace {
struct Build {
    IBuilder* builder = nullptr;
    INetworkDefinition* network = nullptr;
    nvonnxparser::IParser* parser = nullptr;
    IBuilderConfig* config = nullptr;
    IOptimizationProfile* profile = nullptr;
};
HMODULE g_parser_lib = nullptr;
}  // namespace

extern "C" {

void* trt_build_begin(const wchar_t* parser_dll, const char* onnx_path, int strongly_typed) {
    if (g_lib == nullptr) { fail("trt_init not called"); return nullptr; }
    using BuilderFn = void* (*)(void*, int32_t);
    auto create_builder = reinterpret_cast<BuilderFn>(GetProcAddress(g_lib, "createInferBuilder_INTERNAL"));
    if (create_builder == nullptr) { fail("createInferBuilder_INTERNAL not found"); return nullptr; }
    if (g_parser_lib == nullptr) {
        g_parser_lib = LoadLibraryExW(parser_dll, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (g_parser_lib == nullptr) { fail("LoadLibrary(nvonnxparser) failed: " + std::to_string(GetLastError())); return nullptr; }
    }
    using ParserFn = void* (*)(void*, void*, int);
    auto create_parser = reinterpret_cast<ParserFn>(GetProcAddress(g_parser_lib, "createNvOnnxParser_INTERNAL"));
    if (create_parser == nullptr) { fail("createNvOnnxParser_INTERNAL not found"); return nullptr; }
    auto* b = new Build();
    b->builder = static_cast<IBuilder*>(create_builder(&g_logger, NV_TENSORRT_VERSION));
    if (b->builder == nullptr) { delete b; fail("createInferBuilder failed"); return nullptr; }
    uint32_t flags = strongly_typed ? (1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)) : 0U;
    b->network = b->builder->createNetworkV2(flags);
    b->parser = static_cast<nvonnxparser::IParser*>(create_parser(b->network, &g_logger, NV_ONNX_PARSER_VERSION));
    if (b->parser == nullptr || !b->parser->parseFromFile(onnx_path, static_cast<int>(ILogger::Severity::kWARNING))) {
        std::string msg = "ONNX parse failed:";
        if (b->parser != nullptr) {
            for (int32_t i = 0; i < b->parser->getNbErrors(); ++i) msg += std::string(" ") + b->parser->getError(i)->desc();
        }
        fail(msg);
        return nullptr;
    }
    b->config = b->builder->createBuilderConfig();
    b->profile = b->builder->createOptimizationProfile();
    return b;
}

int trt_build_profile(void* handle, const char* name, const int64_t* mn, const int64_t* opt, const int64_t* mx, int rank) {
    auto* b = static_cast<Build*>(handle);
    Dims d0{}, d1{}, d2{};
    d0.nbDims = d1.nbDims = d2.nbDims = rank;
    for (int i = 0; i < rank; ++i) { d0.d[i] = mn[i]; d1.d[i] = opt[i]; d2.d[i] = mx[i]; }
    if (!b->profile->setDimensions(name, OptProfileSelector::kMIN, d0) ||
        !b->profile->setDimensions(name, OptProfileSelector::kOPT, d1) ||
        !b->profile->setDimensions(name, OptProfileSelector::kMAX, d2)) {
        return fail(std::string("profile failed for ") + name);
    }
    return 0;
}

int trt_build_num_inputs(void* handle) { return static_cast<Build*>(handle)->network->getNbInputs(); }

const char* trt_build_input_name(void* handle, int i) { return static_cast<Build*>(handle)->network->getInput(i)->getName(); }

int trt_build_input_dims(void* handle, int i, int64_t* dims, int cap) {
    return write_dims(static_cast<Build*>(handle)->network->getInput(i)->getDimensions(), dims, cap);
}

// tf32: 1 keeps TensorRT's default TF32 for FP32 layers (weakly typed networks only)
int trt_build_finish(void* handle, int64_t workspace, int opt_level, int tf32, const wchar_t* out_path) {
    auto* b = static_cast<Build*>(handle);
    b->config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, static_cast<size_t>(workspace));
    b->config->setBuilderOptimizationLevel(opt_level);
    if (!tf32) b->config->clearFlag(BuilderFlag::kTF32);
    if (b->network->getNbInputs() > 0) b->config->addOptimizationProfile(b->profile);
    IHostMemory* plan = b->builder->buildSerializedNetwork(*b->network, *b->config);
    int rc = 0;
    if (plan == nullptr) {
        rc = fail("buildSerializedNetwork failed");
    } else {
        FILE* f = _wfopen(out_path, L"wb");
        if (f == nullptr) {
            rc = fail("cannot write the plan");
        } else {
            fwrite(plan->data(), 1, plan->size(), f);
            fclose(f);
        }
        delete plan;
    }
    delete b->parser;
    delete b->network;
    delete b->config;
    delete b->builder;
    delete b;
    return rc;
}

}  // extern "C"

extern "C" int trt_preload(const wchar_t* path) {
    // TensorRT finds nvinfer_builder_resource_*.dll by name; a module that is already loaded is found
    // regardless of the search path (Python's tensorrt_libs preloads every DLL in its folder)
    if (LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH) == nullptr) {
        return fail("LoadLibrary failed: " + std::to_string(GetLastError()));
    }
    return 0;
}
