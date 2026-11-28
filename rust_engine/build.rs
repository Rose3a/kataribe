fn main() {
    println!("cargo:rerun-if-changed=shim/trt_shim.cpp");
    println!("cargo:rerun-if-changed=shim/cuda_stub/cuda_runtime_api.h");
    cc::Build::new()
        .cpp(true)
        .file("shim/trt_shim.cpp")
        .include("third_party/tensorrt-11.3/include")
        .include("shim/cuda_stub")
        .flag_if_supported("/std:c++17")
        .flag_if_supported("/EHsc")
        .define("NOMINMAX", None)
        .warnings(false)
        .compile("trt_shim");
}
