# PocketVina-GPU docking engine.
# Modified by the PocketVina authors.
#
#   make boost          download and build the pinned static Boost libraries for the default BOOST_ROOT
#   make                build ./PocketVina-GPU, the engine the Python package runs (pip ships it as package data)
#   make install        copy it to $(PREFIX)/bin/pocketvina-engine and the OpenCL kernel sources it compiles at first
#                       use to $(PREFIX)/share/pocketvina/OpenCL ($(DESTDIR) is prepended when set)
#   make source, debug  developer builds that always rebuild the OpenCL kernels
#   make print          show the settings
#
# BOOST_ROOT, OPENCL_ROOT, PREFIX, CXX, CXXFLAGS and LDFLAGS are taken from the environment or the command line, e.g.
#   make BOOST_ROOT=$CONDA_PREFIX OPENCL_ROOT=$CONDA_PREFIX && make install PREFIX=$CONDA_PREFIX
# BOOST_ROOT can be a Boost source tree with static libraries under lib/ or an
# installed prefix with headers under include/ and shared or static libraries under lib/.
# BOOST_LIB_PATH and OPENCL_LIB_PATH are the names used before v0.2.
BOOST_VERSION := 1.93.0
BOOST_DIR := boost_$(subst .,_,$(BOOST_VERSION))
BOOST_SHA256 := 63439228b95bae035ca1c61c3e30fce9d85ffd1adb3ccb759ef99f017b9aa9c2
BOOST_JOBS ?= 2
BOOST_LIB_PATH ?= $(CURDIR)/$(BOOST_DIR)
BOOST_ROOT ?= $(BOOST_LIB_PATH)
OPENCL_LIB_PATH ?= /usr/local/cuda
OPENCL_ROOT ?= $(OPENCL_LIB_PATH)
PREFIX ?= /usr/local
ifeq ($(origin CXX),default)
CXX = gcc
endif
CXXFLAGS ?=
LDFLAGS ?=
WORK_DIR=$(CURDIR)
OPENCL_VERSION=-DOPENCL_3_0
GPU_PLATFORM=-DNVIDIA_PLATFORM

# Should not be modified
ENGINE=PocketVina-GPU
INSTALL_BIN=$(DESTDIR)$(PREFIX)/bin
INSTALL_SHARE=$(DESTDIR)$(PREFIX)/share/pocketvina
ifneq ($(wildcard $(BOOST_ROOT)/lib/libboost_program_options.so* $(BOOST_ROOT)/lib/libboost_filesystem.so*),)
BOOST_RPATH=-Wl,-rpath,$(BOOST_ROOT)/lib
endif
# Boost.System is header-only since Boost 1.69; its stub library is gone in Boost 1.89
BOOST_SYSTEM_LIB=$(if $(wildcard $(BOOST_ROOT)/lib/libboost_system.*),-lboost_system)
BOOST_INC_PATH=-I$(BOOST_ROOT) -I$(BOOST_ROOT)/boost
VINA_GPU_INC_PATH=-I$(WORK_DIR)/lib -I$(WORK_DIR)/OpenCL/inc
OPENCL_INC_PATH=-I$(OPENCL_ROOT)/include
# Prefer the selected Boost over any version installed alongside the OpenCL headers.
INSTALLED_INC_PATH=-I$(BOOST_ROOT)/include
LIB1=-L$(BOOST_ROOT)/lib -lboost_program_options $(BOOST_SYSTEM_LIB) -lboost_filesystem -lOpenCL
LIB2=-lstdc++ -lstdc++fs
LIB3=-lm -lpthread
LIB_PATH=-L$(BOOST_ROOT)/lib -L$(OPENCL_ROOT)/lib64 -L$(OPENCL_ROOT)/lib $(BOOST_RPATH)
SRC=./lib/*.cpp ./main/opencl_devices.cpp ./OpenCL/src/wrapcl.cpp
MACRO=$(OPENCL_VERSION) $(GPU_PLATFORM) #-DDISPLAY_SUCCESS -DDISPLAY_ADDITION_INFO
COMPILE=$(CXX) -o $(ENGINE) $(CXXFLAGS) $(BOOST_INC_PATH) $(VINA_GPU_INC_PATH) $(INSTALLED_INC_PATH) $(OPENCL_INC_PATH) ./main/main.cpp
LINK=$(SRC) $(LDFLAGS) $(LIB1) $(LIB2) $(LIB3) $(LIB_PATH) $(MACRO) $(OPTION)
# OpenCL kernels: `make` builds an engine that loads Kernel1_Opt.bin/Kernel2_Opt.bin from opencl_binary_path and,
# if they are missing or rejected by the driver, builds them from $POCKETVINA_KERNEL_SRC/OpenCL (default ".") and
# saves them there (never into the working directory or that source tree). `make source` and `make debug` always
# rebuild the kernels (for kernel development).
.PHONY: all out source debug install clean print
all:out

# Static source build shared by Colab and Docker. A plain make never downloads dependencies.
.PHONY: boost
boost:
	@set -eu; \
	dest="$(CURDIR)/$(BOOST_DIR)"; \
	if test -f "$$dest/include/boost/version.hpp" && test -f "$$dest/lib/libboost_program_options.a" && \
	   test -f "$$dest/lib/libboost_filesystem.a"; then exit 0; fi; \
	if test -e "$$dest"; then echo "Incomplete Boost installation at $$dest" >&2; exit 1; fi; \
	work=$$(mktemp -d "$(CURDIR)/.boost-build-XXXXXXXX"); \
	trap 'rm -rf "$$work"' EXIT; \
	cd "$$work"; \
	wget -nv "https://archives.boost.io/release/$(BOOST_VERSION)/source/$(BOOST_DIR).tar.gz" -O boost.tar.gz; \
	echo "$(BOOST_SHA256)  boost.tar.gz" | sha256sum -c -; \
	tar -xzf boost.tar.gz; \
	cd "$(BOOST_DIR)"; \
	./bootstrap.sh --with-libraries=program_options,filesystem; \
	./b2 --prefix="$$work/prefix" link=static runtime-link=static threading=multi variant=release \
	    cxxstd=17 -j$(BOOST_JOBS) install; \
	test -f "$$work/prefix/lib/libboost_program_options.a"; \
	test -f "$$work/prefix/lib/libboost_filesystem.a"; \
	mv -T "$$work/prefix" "$$dest"

out:./main/main.cpp
	$(COMPILE) -O3 $(LINK) -DNDEBUG
source:./main/main.cpp
	$(COMPILE) -O3 $(LINK) -DNDEBUG -DBUILD_KERNEL_FROM_SOURCE
debug:./main/main.cpp
	$(COMPILE) -g $(LINK) -DBUILD_KERNEL_FROM_SOURCE
# installs the engine `make` built (or the prebuilt one of a source checkout); pocketvina finds it on PATH and its
# kernel sources in ../share/pocketvina, unless its package holds an engine binary of its own (pip install of a
# checkout), which comes first: then set POCKETVINA_ENGINE=pocketvina-engine
install:
	@test -x $(ENGINE) || { echo "make install: there is no ./$(ENGINE), run make first" >&2; exit 1; }
	install -d $(INSTALL_BIN) $(INSTALL_SHARE)/OpenCL/inc $(INSTALL_SHARE)/OpenCL/src/kernels
	install -m 755 $(ENGINE) $(INSTALL_BIN)/pocketvina-engine
	install -m 644 OpenCL/inc/*.h $(INSTALL_SHARE)/OpenCL/inc
	install -m 644 OpenCL/src/kernels/*.cl $(INSTALL_SHARE)/OpenCL/src/kernels
clean:
	rm -f $(ENGINE)
print:
	@echo "WORK_DIR = $(WORK_DIR)"
	@echo "BOOST_ROOT = $(BOOST_ROOT)"
	@echo "BOOST_LIB_PATH = $(BOOST_LIB_PATH)"
	@echo "OPENCL_ROOT = $(OPENCL_ROOT)"
	@echo "PREFIX = $(PREFIX)"
	@echo "CXX = $(CXX)"
	@echo "CXXFLAGS = $(CXXFLAGS)"
	@echo "LDFLAGS = $(LDFLAGS)"
