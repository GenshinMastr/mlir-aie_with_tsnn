#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. && ME

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))

include ${srcdir}/../../programming_examples/makefile-common

CHESS ?= false

#devicename ?= $(if $(filter 1,$(NPU2)),npu2,npu)
devicename = npu2
targetname = lif
mlirFileName = aie

T ?= 32
C ?= 1
H ?= 2
W ?= 16
threshold ?= 2
decay_factor ?= 1
reset ?= 1.0
hard_reset ?= 1
vectorized ?= 1
trace_size ?= 16384

input_file ?= input.txt
output_file ?= output.txt
trace_file ?= log/trace_lif.txt
kernel_name ?= MLIR_AIE

ifeq ($(devicename),npu2)
VPATH := ${srcdir}/../../aie_kernels/my_custom
else
VPATH := ${srcdir}/../../aie_kernels/my_custom
endif

# My_lif keeps a single Python entrypoint for MLIR generation.
aie_py_src = lif_placed.py
aie_py_placed_src = lif_placed.py

all: build/snn_neuron.o build/final.xclbin

build/snn_neuron.o: snn_neuron.cc
	mkdir -p ${@D}
ifeq ($(devicename),npu)
ifeq ($(CHESS), true)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2_FLAGS} -c $< -o ${@F};
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang ${PEANOWRAP2_FLAGS} -c $< -o ${@F}
endif
else ifeq ($(devicename),npu2)
ifeq ($(CHESS), true)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} -c $< -o ${@F};
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang ${PEANOWRAP2P_FLAGS} -c $< -o ${@F}
endif
else
	echo "Device type not supported"
endif

build/aie2.mlir: ${srcdir}/${aie_py_src}
	mkdir -p ${@D}
	python3 $< ${devicename} ${T} ${C} ${H} ${W} ${threshold} ${decay_factor} ${reset} ${hard_reset} ${vectorized} 0 > $@

build/aie2_trace.mlir: ${srcdir}/${aie_py_placed_src}
	mkdir -p ${@D}
	python3 $< ${devicename} ${T} ${C} ${H} ${W} ${threshold} ${decay_factor} ${reset} ${hard_reset} ${vectorized} ${trace_size} > $@

build/aie2_sca.mlir: ${srcdir}/${aie_py_src}
	mkdir -p ${@D}
	python3 $< ${devicename} ${T} ${C} ${H} ${W} ${threshold} ${decay_factor} ${reset} ${hard_reset} 0 0 > $@

build/final.xclbin: build/aie2.mlir build/snn_neuron.o
	mkdir -p ${@D}
ifeq ($(CHESS), true)
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		 --xclbin-name=${@F} --npu-insts-name=insts.bin $(<:%=../%)
else
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		--no-xchesscc --no-xbridge --xclbin-name=${@F} --npu-insts-name=insts.bin $(<:%=../%)
endif

build/final_trace.xclbin: build/aie2_trace.mlir build/snn_neuron.o
	mkdir -p ${@D}
ifeq ($(CHESS), true)
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		--xclbin-name=${@F} --npu-insts-name=insts_trace.bin $(<:%=../%)
else
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		--no-xchesscc --no-xbridge --xclbin-name=${@F} --npu-insts-name=insts_trace.bin $(<:%=../%)
endif

build/final_sca.xclbin: build/aie2_sca.mlir build/snn_neuron.o
	mkdir -p ${@D}
ifeq ($(CHESS), true)
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		 --xclbin-name=${@F} --npu-insts-name=insts_sca.bin $(<:%=../%)
else
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		--no-xchesscc --no-xbridge --xclbin-name=${@F} --npu-insts-name=insts_sca.bin $(<:%=../%)
endif

run: build/final.xclbin
	${powershell} python3 ${srcdir}/test.py -x build/final.xclbin -i build/insts.bin -k ${kernel_name} \
		--T ${T} --C ${C} --H ${H} --W ${W} --threshold ${threshold} --decay_factor ${decay_factor} \
		--reset ${reset} --hard_reset ${hard_reset} --input-file "${input_file}" \
		--output-file "${output_file}"

trace: build/final_trace.xclbin
	${powershell} python3 ${srcdir}/test.py -x build/final_trace.xclbin -i build/insts_trace.bin -k ${kernel_name} \
		--T ${T} --C ${C} --H ${H} --W ${W} --threshold ${threshold} --decay_factor ${decay_factor} \
		--reset ${reset} --hard_reset ${hard_reset} --input-file "${input_file}" \
		--output-file "${output_file}" -t ${trace_size} --trace-file "${trace_file}"
	${srcdir}/../../python/utils/trace/parse.py --input ${trace_file} --mlir build/aie2_trace.mlir --output log/trace_lif.json
	${srcdir}/../../python/utils/trace/get_trace_summary.py --input log/trace_lif.json

run_sca: build/final_sca.xclbin
	${powershell} python3 ${srcdir}/test.py -x build/final_sca.xclbin -i build/insts_sca.bin -k ${kernel_name} \
		--T ${T} --C ${C} --H ${H} --W ${W} --threshold ${threshold} --decay_factor ${decay_factor} \
		--reset ${reset} --hard_reset ${hard_reset} --input-file "${input_file}" \
		--output-file "${output_file}"

clean:
	rm -rf build *.elf* *.lst *.bif aie2.mlir.prj log* *.xclbin sim \
		chess* *.o insts.bin insts_trace.bin insts_sca.bin \
		*.log aie_partition.json *.bin BOOT.BIN _x test.exe output.txt
