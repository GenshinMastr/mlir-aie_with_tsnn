//===- snn_neuron.cc -------------------------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. && ME
//
//===----------------------------------------------------------------------===//

#define NOCPP

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <aie_api/aie.hpp>

#include "../aie_kernel_utils.h"

constexpr int VECTOR_SIZE = 16;


__attribute__((noinline)) 
void snn_neuron_aie_simd_(int32_t *restrict in, 
                          int32_t *restrict out,
                          float *restrict in_membrane,
                          float *restrict out_membrane,
                          const float threshold,
                          const float decay_factor,
                          const float reset,
                          const int32_t hard_reset,
                          const int32_t width) {
    aie::vector<float, VECTOR_SIZE> v_reset;

    if (reset == -1)
        v_reset = aie::broadcast<float, VECTOR_SIZE>(0);
    else
        v_reset = aie::broadcast<float, VECTOR_SIZE>(reset);

    const aie::vector<float, VECTOR_SIZE> v_threshold = aie::broadcast<float, VECTOR_SIZE>(threshold);
    const aie::vector<float, VECTOR_SIZE> v_decay_factor = aie::broadcast<float, VECTOR_SIZE>(decay_factor);
    const aie::vector<int32_t, VECTOR_SIZE> v_one_int = aie::broadcast<int32_t, VECTOR_SIZE>(1);

    aie::vector<float, VECTOR_SIZE> g_membrane_potential = aie::zeros<float, VECTOR_SIZE>();

    int32_t* inPtr = in;
    int32_t* outPtr = out;
    float* inMemPtr = in_membrane;
    float* outMemPtr = out_membrane;

    const int32_t width_aligned = (width / VECTOR_SIZE) * VECTOR_SIZE;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(8)
    for (int j = 0; j < width_aligned; j += VECTOR_SIZE) {
        aie::vector<float, VECTOR_SIZE> g_membrane_potential = aie::load_v<VECTOR_SIZE>(inMemPtr);

        // Load input spikes for VECTOR_SIZE neurons, int32_t
        aie::vector<int32_t, VECTOR_SIZE> v_spikes_t = aie::load_v<VECTOR_SIZE>(inPtr);
        inPtr += VECTOR_SIZE;

        // Convert input spikes from int32_t -> float
        aie::vector<float, VECTOR_SIZE> v_spikes = aie::to_float(v_spikes_t);

        // 1. Decay membrane
        auto acc = aie::mul(g_membrane_potential, v_decay_factor);
        g_membrane_potential = aie::to_vector<float>(acc);

        // 2. Add spikes
        g_membrane_potential = aie::add(g_membrane_potential, v_spikes);

        // 3. Fire mask
        auto v_fire_mask = aie::ge(g_membrane_potential, v_threshold);

        // 4. Reset membrane if fired. hard_reset == 1 to set the membrane to 0
        const auto v_zero = aie::zeros<float, VECTOR_SIZE>();
        if(hard_reset == 1)
        {
            g_membrane_potential = aie::select(g_membrane_potential, v_zero, v_fire_mask);
        }
        else
        {
            auto v_subtracted = aie::sub(g_membrane_potential, v_reset);
            g_membrane_potential = aie::select(g_membrane_potential, v_subtracted, v_fire_mask);
        }


        // 5. Generate output spikes (int32) without float-to-fixed conversion
        const auto v_zero_int = aie::zeros<int32_t, VECTOR_SIZE>();
        aie::vector<int32_t, VECTOR_SIZE> v_output = aie::select(
            v_zero_int,
            v_one_int,
            v_fire_mask
        );

        // 6. Store output
        aie::store_v(outPtr, v_output);
        outPtr += VECTOR_SIZE;

        aie::store_v(outMemPtr, g_membrane_potential);
        inMemPtr += VECTOR_SIZE;
        outMemPtr += VECTOR_SIZE;
    }

    event1();  // Optional profiling/event marker
}

__attribute__((noinline)) void snnNeuron_aie_integer_(int32_t *restrict in, int32_t *restrict out, float *restrict inMem, float *restrict outMem, const float threshold, float decay_factor, float reset, int32_t hard_reset, const int32_t width){
    const float reset_value = (reset == -1.0f) ? 0.0f : reset;

    for (int n = 0; n < width; ++n) {
        float membrane_potential = inMem[n];
        membrane_potential = membrane_potential * decay_factor + static_cast<float>(in[n]);

        if(membrane_potential >= threshold)
        {
            out[n] = 1;
            if(hard_reset == 1)
            {
                membrane_potential = 0.0f;
            }else
            {
                membrane_potential -= reset_value;
            }
        }
        else
        {
            out[n] = 0;
        }

        outMem[n] = membrane_potential;
    }
}

extern "C" {

void snnNeuronLineSimd(int32_t *in, int32_t *out, float *inMem, float *outMem, float threshold, float decay_factor, float reset, int32_t hard_reset, int32_t lineWidth){
    snn_neuron_aie_simd_(in, out, inMem, outMem, threshold, decay_factor, reset, hard_reset, lineWidth);
}

void snnNeuronLineScalar(int32_t *in, int32_t *out, float *inMem, float *outMem, float threshold, float decay_factor, float reset, int32_t hard_reset, int32_t lineWidth){
        snnNeuron_aie_integer_(in, out, inMem, outMem, threshold, decay_factor, reset, hard_reset, lineWidth);
}

} // extern "C"
