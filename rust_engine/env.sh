# source this: Rust toolchain kept inside this folder (.toolchain), nothing installed system-wide
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CARGO_HOME="$(cygpath -w "$HERE/.toolchain/cargo")"
export RUSTUP_HOME="$(cygpath -w "$HERE/.toolchain/rustup")"
export PATH="$HERE/.toolchain/cargo/bin:$PATH"
