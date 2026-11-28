# make: builds build/libgnahost.so and the C++ probes (needs /usr/local/include/gna and /usr/local/lib/libgna)
CXX ?= g++
CXXFLAGS ?= -O2
INC = -I/usr/local/include/gna
LIB = -L/usr/local/lib -lgna
PROBES = gna_conv gna_bench gna_chain gna_conv_act
all: build/libgnahost.so $(addprefix build/,$(PROBES))
build:
	mkdir -p build && chmod 755 build
build/libgnahost.so: src/gnahost.cpp | build
	$(CXX) $(CXXFLAGS) -fPIC -shared -o $@ $< $(INC) $(LIB) && chmod 755 $@
build/%: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -o $@ $< $(INC) $(LIB)
clean:
	rm -rf build
.PHONY: all clean
