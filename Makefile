CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
LIB      := src/Json.cpp src/QgcMission.cpp src/SigMF.cpp src/RcsProfile.cpp src/Config.cpp src/ChannelEngine.cpp src/FractionalDelay.cpp
OBJ      := $(LIB:src/%.cpp=build/%.o)

all: build/echo_twin build/et_wavegen

build/%.o: src/%.cpp $(wildcard include/et/*.h) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
build/echo_twin: build/main.o $(OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@
build/et_wavegen: build/wavegen.o $(OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@
build:
	mkdir -p build
clean:
	rm -rf build
.PHONY: all clean
