CXX = clang++
CXXFLAGS = -std=c++20 -O3 -ffast-math -mcpu=apple-m1 -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
FRAMEWORKS = -framework Metal -framework Foundation

all: qwen4flash test_kernels

qwen4flash: src/main.mm src/engine.mm src/model_weights.mm src/engine.hpp src/http_server.hpp src/model_weights.hpp src/ple_streamer.hpp src/tokenizer.hpp src/json.hpp
	$(CXX) $(CXXFLAGS) src/main.mm src/engine.mm src/model_weights.mm $(FRAMEWORKS) -o qwen4flash

test_kernels: src/test_kernels.mm src/kernels.metal
	$(CXX) $(CXXFLAGS) src/test_kernels.mm $(FRAMEWORKS) -o test_kernels

clean:
	rm -f qwen4flash test_kernels
