#
# This file is licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc.

srcdir := $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
project_root := $(abspath ${srcdir}/../..)

include ${project_root}/programming_examples/makefile-common

CHESS ?= false

devicename ?= $(if $(filter 1,$(NPU2)),npu2,npu)
targetname = conv2d
mlirFileName = aie

# Target OCR layer:
# /backbone/blocks2/blocks2.0/pw_conv/reparam_conv/Conv
# shape: [1, 16, 96, 480] -> [1, 32, 96, 480]
width = 480
height = 96
in_channels = 16
out_channels = 32
vectorized ?= true
trace_size = 16384

model_dir ?= ocr_tensors_output/det_model
layer_name ?= /backbone/blocks2/blocks2.0/pw_conv/reparam_conv/Conv
shift ?= 10
output_int8 ?= log/aie_output_int8.npy
output_float ?= log/aie_output_float.npy
output_meta ?= log/aie_output_meta.json
validate_atol ?= 0.25
validate_min_acc ?= 99.0
validate_min_int8_exact ?= 99.99
validate_postprocess ?= per-channel-affine

ifeq ($(devicename),npu2)
VPATH := ${project_root}/aie_kernels/aie2p
else
VPATH := ${project_root}/aie_kernels/aie2
endif

ifeq ($(vectorized),true)
VECTORIZED_FLAGS = -DINT8_ACT
else
VECTORIZED_FLAGS = -DSCALAR -DINT8_ACT
endif

# My_conv2d keeps a single Python entrypoint for MLIR generation.
aie_py_src = conv2d_placed.py
aie_py_placed_src = conv2d_placed.py

all: build/conv2dk1_i8.o build/final.xclbin

build/conv2dk1_i8.o: conv2dk1_i8.cc
	mkdir -p ${@D}
ifeq ($(devicename),npu)
ifeq ($(CHESS), true)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2_FLAGS} ${VECTORIZED_FLAGS} -c $< -o ${@F};
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang ${PEANOWRAP2_FLAGS} ${VECTORIZED_FLAGS} -c $< -o ${@F}
endif
else ifeq ($(devicename),npu2)
ifeq ($(CHESS), true)
	cd ${@D} && xchesscc_wrapper ${CHESSCCWRAP2P_FLAGS} ${VECTORIZED_FLAGS} -c $< -o ${@F};
else
	cd ${@D} && ${PEANO_INSTALL_DIR}/bin/clang ${PEANOWRAP2P_FLAGS} ${VECTORIZED_FLAGS} -c $< -o ${@F}
endif
else
	echo "Device type not supported"
endif

build/aie2.mlir: ${srcdir}/${aie_py_src}
	mkdir -p ${@D}
	python3 $< ${devicename} ${width} ${height} ${in_channels} ${out_channels} 0 ${shift} > $@

build/aie2_trace.mlir: ${srcdir}/${aie_py_placed_src}
	mkdir -p ${@D}
	python3 $< ${devicename} ${width} ${height} ${in_channels} ${out_channels} ${trace_size} ${shift} > $@

build/final.xclbin: build/aie2.mlir build/conv2dk1_i8.o
	mkdir -p ${@D}
ifeq ($(CHESS), true)
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		 --xclbin-name=${@F} --npu-insts-name=insts.bin $(<:%=../%)
else
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		--no-xchesscc --no-xbridge --xclbin-name=${@F} --npu-insts-name=insts.bin $(<:%=../%)
endif

build/final_trace.xclbin: build/aie2_trace.mlir build/conv2dk1_i8.o
	mkdir -p ${@D}
ifeq ($(CHESS), true)
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		--xclbin-name=${@F} --npu-insts-name=insts_trace.bin $(<:%=../%)
else
	cd ${@D} && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
		--no-xchesscc --no-xbridge --xclbin-name=${@F} --npu-insts-name=insts_trace.bin $(<:%=../%)
endif

run_py:
	@if [ ! -f build/final.xclbin ] || [ ! -f build/insts.bin ] || [ ! -f build/.last_shift ] || [ "`cat build/.last_shift`" != "${shift}" ]; then \
		echo "[INFO] shift changed -> rebuilding xclbin for shift=${shift}"; \
		rm -f build/aie2.mlir build/final.xclbin build/insts.bin; \
		${MAKE} build/final.xclbin; \
		echo "${shift}" > build/.last_shift; \
	fi
	${powershell} python3 ${srcdir}/test.py -x build/final.xclbin -i build/insts.bin -k MLIR_AIE --mode ocr -wd ${width} -ht ${height} -ic ${in_channels} -oc ${out_channels} --model_dir "${model_dir}" --layer_name "${layer_name}" --shift ${shift} --save_output "${output_int8}" --save_output_float "${output_float}" --save_meta "${output_meta}"

validate_py: run_py
	${powershell} python3 ${srcdir}/validate_ocr_layer_int8.py --meta "${output_meta}" --atol ${validate_atol} --min_accuracy ${validate_min_acc} --min_int8_exact ${validate_min_int8_exact} --postprocess ${validate_postprocess}

trace_py: build/final_trace.xclbin
	${powershell} python3 ${srcdir}/test.py -x build/final_trace.xclbin -i build/insts_trace.bin -k MLIR_AIE -wd ${width} -ht ${height} -ic ${in_channels} -oc ${out_channels} -t ${trace_size}
	${project_root}/python/utils/trace/parse.py --input log/trace_conv2d.txt --mlir build/aie2_trace.mlir --output log/trace_conv2d.json
	${project_root}/python/utils/trace/get_trace_summary.py --input log/trace_conv2d.json

clean:
	rm -rf build *.elf* *.lst *.bif aie2.mlir.prj log* *.xclbin sim \
		chess* *.o insts.bin \
		*.log aie_partition.json *.bin BOOT.BIN _x test.exe
