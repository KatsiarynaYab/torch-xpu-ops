# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

skip_dict = {
    # tensor(0.-0.j, device='xpu:0', dtype=torch.complex32) tensor(nan+nanj, device='xpu:0', dtype=torch.complex32) (1.5707964+0j)
    "test_unary_ufuncs_xpu.py": (
        "test_reference_numerics_small_acos_xpu_complex32",
        "test_reference_numerics_small_asin_xpu_complex32",
        "test_reference_numerics_small_asinh_xpu_complex32",
        "test_reference_numerics_small_atan_xpu_complex32",
        "test_reference_numerics_small_atanh_xpu_complex32",
        # Need to check compiler std::sin() on inf+infj
        "test_reference_numerics_extremal__refs_sin_xpu_complex128",
        "test_reference_numerics_extremal__refs_sin_xpu_complex64",
        "test_reference_numerics_extremal_nn_functional_tanhshrink_xpu_complex128",
        "test_reference_numerics_extremal_nn_functional_tanhshrink_xpu_complex64",
        "test_reference_numerics_extremal_sin_xpu_complex128",
        "test_reference_numerics_extremal_sin_xpu_complex64",
        "test_reference_numerics_extremal_sinh_xpu_complex128",
        "test_reference_numerics_extremal_sinh_xpu_complex64",
        "test_reference_numerics_large__refs_sin_xpu_complex32",
        "test_reference_numerics_large_sin_xpu_complex32",
        # Known issue of exp accuracy
        # tensor(13437.7000-501.j, device='xpu:0', dtype=torch.complex128) tensor(inf+infj, device='xpu:0', dtype=torch.complex128) (-inf+infj)
        "test_reference_numerics_large__refs_exp_xpu_complex128",
        "test_reference_numerics_large_exp_xpu_complex128",
        "test_reference_numerics_small_exp_xpu_complex32",
        "test_reference_numerics_normal_special_i1_xpu_float32",
        "test_reference_numerics_normal_sigmoid_xpu_complex32",
        "test_reference_numerics_small_sigmoid_xpu_complex32",
        # New BMG failures: complex extremal/large produce nan vs reference
        "test_reference_numerics_extremal__refs_atan_xpu_complex128",
        "test_reference_numerics_extremal__refs_atan_xpu_complex64",
        "test_reference_numerics_extremal__refs_atanh_xpu_complex128",
        "test_reference_numerics_extremal__refs_atanh_xpu_complex64",
        "test_reference_numerics_extremal__refs_nn_functional_tanhshrink_xpu_complex128",
        "test_reference_numerics_extremal__refs_sinh_xpu_complex128",
        "test_reference_numerics_extremal__refs_sinh_xpu_complex64",
        "test_reference_numerics_extremal__refs_tan_xpu_complex128",
        "test_reference_numerics_extremal__refs_tanh_xpu_complex128",
        "test_reference_numerics_extremal_atanh_xpu_complex128",
        "test_reference_numerics_extremal_atanh_xpu_complex64",
        "test_reference_numerics_extremal_square_xpu_complex128",
        "test_reference_numerics_extremal_square_xpu_complex64",
        "test_reference_numerics_extremal_tan_xpu_complex128",
        "test_reference_numerics_extremal_tanh_xpu_complex128",
        "test_reference_numerics_large__refs_cos_xpu_complex32",
        "test_reference_numerics_large__refs_cosh_xpu_complex32",
        "test_reference_numerics_large__refs_exp_xpu_complex32",
        "test_reference_numerics_large__refs_sigmoid_xpu_complex32",
        "test_reference_numerics_large__refs_sinh_xpu_complex32",
        "test_reference_numerics_large__refs_tan_xpu_complex32",
        "test_reference_numerics_large__refs_tanh_xpu_complex32",
        "test_reference_numerics_large_cos_xpu_complex32",
        "test_reference_numerics_large_cosh_xpu_complex32",
        "test_reference_numerics_large_exp_xpu_complex32",
        "test_reference_numerics_large_sigmoid_xpu_complex32",
        "test_reference_numerics_large_sinh_xpu_complex32",
        "test_reference_numerics_large_tan_xpu_complex32",
        "test_reference_numerics_large_tanh_xpu_complex32",
    ),
    # https://github.com/intel/torch-xpu-ops/issues/1171
    # AssertionError: 'Assertion maxind >= 0 && maxind < outputImageSize failed' not found in '\nAssertHandler::printMessage\n' : The expected error was not found
    "nn/test_pooling_xpu.py": (
        "test_MaxUnpool_index_errors_case1_xpu",
        "test_MaxUnpool_index_errors_case2_xpu",
        "test_MaxUnpool_index_errors_case4_xpu",
        "test_MaxUnpool_index_errors_case6_xpu",
        "test_MaxUnpool_index_errors_case7_xpu",
        "test_MaxUnpool_index_errors_case9_xpu",
    ),
    # B580 has only ~11.6 GB; large tensor allocations request 16-32 GiB and OOM
    "test_tensor_creation_ops_xpu.py": (
        "test_ones_large_xpu_complex128",
        "test_ones_large_xpu_complex64",
        "test_ones_large_xpu_float64",
        "test_ones_large_xpu_int64",
        "test_zeros_large_xpu_complex64",
        "test_zeros_large_xpu_float64",
        "test_zeros_large_xpu_int64",
    ),
    # complex128 prod accumulation accuracy mismatch on BMG
    "test_reductions_xpu.py": (
        "test_noncontiguous_expanded__refs_prod_xpu_complex128",
        "test_noncontiguous_expanded_masked_prod_xpu_complex128",
        "test_noncontiguous_transposed__refs_prod_xpu_complex128",
        "test_noncontiguous_transposed_masked_prod_xpu_complex128",
        "test_ref_duplicate_values__refs_prod_xpu_complex128",
        "test_ref_duplicate_values_masked_prod_xpu_complex128",
        "test_ref_duplicate_values_prod_xpu_complex128",
        "test_ref_small_input__refs_prod_xpu_complex128",
        "test_ref_small_input_masked_prod_xpu_complex128",
        "test_reference_masked_masked_prod_xpu_complex128",
    ),
    # complex128 masked prod sparse mismatch on BMG
    "test_sparse_xpu.py": (
        "test_future_empty_dim_masked_prod_xpu_complex128",
    ),
}
