CARGO = $(CURDIR)/.rust/cargo/bin/cargo
WASM_BINDGEN = $(CURDIR)/.rust/cargo/bin/wasm-bindgen
WASM_OPT = $(CURDIR)/.tools/binaryen-version_134.a/bin/wasm-opt
PYTHON = $(CURDIR)/.venv/bin/python
RUST_ENV = RUSTUP_HOME=$(CURDIR)/.rust/rustup CARGO_HOME=$(CURDIR)/.rust/cargo
ZIG ?= $(shell if command -v zig >/dev/null 2>&1; then echo zig; elif [ -x "$(CURDIR)/.venv/bin/python" ]; then echo "$(CURDIR)/.venv/bin/python -m ziglang"; else echo zig; fi)

WASM_RAW = target/wasm32-unknown-unknown/release/chotu_tts_core.wasm
ZIG_WASM = target/zig/chotu_tts_core_bg.wasm
ZIG_SRC = zig/src/main.zig
ZIG_GLUE = zig/chotu_tts_core.js
WASM_OUT = demo/vendor/chotu_tts_core_bg.wasm
GLUE_OUT = demo/vendor/chotu_tts_core.js
MODEL_OUT = demo/models/chotu_v0_3_stream_i4g32_f16v.ctts

.PHONY: weights wasm wasm-rust size serve analyze quality

weights:
	$(PYTHON) scripts/requantize.py \
		--input models/chotu_v0_3_stream_i8.ctts \
		--output $(MODEL_OUT) --group 32

# Default engine build: pure-Zig WebAssembly (raw ABI, no wasm-bindgen).
wasm:
	mkdir -p target/zig
	$(ZIG) build-exe $(ZIG_SRC) -target wasm32-freestanding -mcpu=generic+simd128 \
		-O ReleaseSmall -fno-entry -rdynamic -fstrip -femit-bin=$(ZIG_WASM)
	$(WASM_OPT) -Oz --enable-simd --enable-bulk-memory \
		--enable-nontrapping-float-to-int --enable-sign-ext \
		--strip-debug --strip-producers \
		$(ZIG_WASM) -o $(WASM_OUT).tmp && mv $(WASM_OUT).tmp $(WASM_OUT)
	cp $(ZIG_GLUE) $(GLUE_OUT)

# Legacy Rust + wasm-bindgen build (kept for A/B comparison against the Zig engine).
wasm-rust:
	RUSTFLAGS="-C target-feature=+simd128 -C panic=abort -C opt-level=s" \
		$(RUST_ENV) $(CARGO) build --release --target wasm32-unknown-unknown -p chotu-tts-core --features wasm
	$(WASM_BINDGEN) $(WASM_RAW) --out-dir demo/vendor --target web --no-typescript
	$(WASM_OPT) -O3 --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
		--enable-sign-ext --strip-debug --strip-producers \
		$(WASM_OUT) -o $(WASM_OUT).tmp && mv $(WASM_OUT).tmp $(WASM_OUT)

size:
	$(PYTHON) scripts/size_report.py

serve:
	python3 -m http.server 8787 --directory demo

analyze:
	$(PYTHON) scripts/analyze.py

quality:
	RUSTFLAGS="-C target-feature=+simd128" \
		$(RUST_ENV) $(CARGO) run --release -p chotu-tts-core --example quality -- \
		assets/voice_zf_wenjing.bin assets/ids_zh.txt \
		models/chotu_v0_3_stream_fp32.ctts models/chotu_v0_3_stream_i8.ctts \
		$(MODEL_OUT)
	$(PYTHON) scripts/compare_pcm.py
