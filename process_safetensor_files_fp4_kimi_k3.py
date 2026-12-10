import argparse
import json
import re
import shutil
from enum import Enum
from typing import Optional, List

import torch
import safetensors.torch as st
import os
import sys
import time
from torch import autograd


def get_parser():
    """
    Creates an argument parser.
    """
    parser = argparse.ArgumentParser(description='Extract individual projection layers from safetesors')
    parser.add_argument('--ckpt-load-path', '-l', type=str,
                        default='/import/ml-sc-nlpcheckpoints-scratch2/bol/llama_3d1/Meta-Llama-3.1-405B-Instruct/',
                        help='Path to load model checkpoint')
    parser.add_argument('--ckpt-store-path', '-s', type=str,
                        default='/import/ml-sc-scratch5/badreddinen/quantization/Llama3.1-405B-Instruct/model/REF/',
                        help='Path to store model checkpoint')
    parser.add_argument('--rounding-mode', type=str, default='RTNE', help='Path to quantization config')
    parser.add_argument('--lm-head', action='store_true', help='Quantize LM head')
    parser.add_argument('--self-attention', action='store_true', help='Quantize Self Attention')
    parser.add_argument('--routed-experts-only', action='store_true', help='Quantize Shared Experts')
    parser.add_argument('--skip-layers', type=str, help='Layer to skip', required=False)
    parser.add_argument('--dequant-fp4', action='store_true', help='Save ckpt as BF16 representation')
    parser.add_argument('--quantize', action='store_true', help='Save ckpt as BF16 representation')
    parser.add_argument('--transpose', action='store_true', help='Save ckpt as BF16 representation')
    parser.add_argument('--pad-and-split', action='store_true', help='Save ckpt as BF16 representation')
    parser.add_argument('--enable-int8', action='store_true', help='Save ckpt as BF16 representation')
    parser.add_argument('--enable-fp8', action='store_true', help='Save ckpt as BF16 representation')
    parser.add_argument('--enable-tse', action='store_true', help='Save ckpt as BF16 representation')
    parser.add_argument('--quantization-config', type=str, help='Path to quantization config')
    parser.add_argument('--partition-size', type=str, help='FP8 partition sizes', required=False)
    parser.add_argument('--checkpoints', type=str, help='Checkpoints to convert', required=False)
    parser.add_argument('--requantize-fp4', action='store_true',
                        help='Dequantize existing FP4 packed weights, requantize at a '
                             'coarser granularity, repack with scales at block size 32.')
    parser.add_argument('--requantize-granularity', type=int, default=128,
                        help='Requantize block size (-1 for row-wise, or a multiple '
                             'of 32 >= 32). Default: 128.')
    return parser


class RoundingMode(Enum):
    RZ = "RZ"
    RTNE = "RTNE"
    RTNO = "RTNO"
    RU = "RU"
    RD = "RD"
    SR = "SR"


class FormatType(Enum):
    FP32 = "FP32"
    FP16 = "FP16"
    BF16 = "BF16"
    RFLOAT16 = "RFLOAT16"
    RFLOAT32 = "RFLOAT32"
    RFLOAT8 = "RFLOAT8"


MANTISSA_SIZE_DTYPE = {
    torch.float32: 23,
    torch.float16: 10,
    torch.bfloat16: 7,
}

EXPONENT_SIZE_DTYPE = {
    torch.float32: 8,
    torch.float16: 5,
    torch.bfloat16: 8,
}

MANTISSA_EXPONENT_SIZE_DTYPE = {
    torch.float32: 31,
    torch.float16: 15,
    torch.bfloat16: 15,
    torch.int32: 31,
    torch.int16: 15,
    torch.int8: 7,
}

INT_REPRESENTATION_DTYPE = {
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}

FORMAT_PACK_DTYPE = {
    FormatType.FP32: torch.float32,
    FormatType.FP16: torch.float16,
    FormatType.BF16: torch.bfloat16,
    FormatType.RFLOAT32: torch.int32,
    FormatType.RFLOAT16: torch.int16,
    FormatType.RFLOAT8: torch.int8
}


class FloatingPointQuantizer:
    def __init__(self,
                 partition_size: List[int],
                 dims: Optional[List[int]] = None,
                 mantissa_size: int = 2,
                 exponent_size: int = 5,
                 enable_inf: bool = True,
                 is_signed: bool = True,
                 enable_denorm: bool = True,
                 rounding_mode: str = "RTNE",
                 enable_saturate: bool = True):
        """
        Create a TensorQuantizer object which will handle the quantisation to a custom format
        :param mantissa_size: output format's mantissa size
        :param exponent_size: output format's exponent size'
        :param enable_inf: whether the custom format supports INF
        :param enable_denorm: whether the custom format supports denormals
        :param rounding_mode: quantisation rounding mode
        :param enable_saturate: in the event of overflow saturate in flag is true or produce INF
        """

        self.partition_dims = dims[:]
        self.partition_size = partition_size[:]
        assert len(self.partition_size) == len(self.partition_dims)
        self.quantization_dims = [d + len(self.partition_size) for d in dims]

        assert RoundingMode(rounding_mode.upper()), f"Unknown rounding mode {rounding_mode.upper()}"

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self._mantissa_size = mantissa_size
        self._exponent_size = exponent_size
        self._enable_inf = enable_inf
        self._enable_denorm = enable_denorm or (self._exponent_size == 0)
        self._rounding_mode = RoundingMode(rounding_mode.upper())
        self._enable_saturate = enable_saturate
        self._is_signed = is_signed

        # Checks
        if self._enable_inf:
            assert (self._mantissa_size > 0 and self._exponent_size > 0), \
                "Enabling INF requires at least one mantissa and one exponent bit"

        self._exponent_bias = torch.empty([1], device=self.device, dtype=torch.float, requires_grad=False)

        self.set_fp_norm_output_masks()
        if (exponent_size == 5 and mantissa_size == 10) and enable_saturate:
            self.format_type = FormatType.FP16
        elif (exponent_size == 8 and mantissa_size == 7) and enable_saturate:
            self.format_type = FormatType.BF16
        elif self.get_num_format_bits() > 16:
            self.format_type = FormatType.RFLOAT32
        elif self.get_num_format_bits() > 8:
            self.format_type = FormatType.RFLOAT16
        else:
            self.format_type = FormatType.RFLOAT8

    def get_format_type(self):
        return self.format_type

    def set_device(self, device: torch.device):
        self.device = device

    def is_saturate_enabled(self):
        return self._enable_saturate

    def is_denorm_enabled(self):
        return self._enable_denorm

    def get_mantissa_sizes(self):
        return torch.tensor([self._mantissa_size], dtype=torch.int32, device=self.device)

    def get_fp_exp_bit_mask(self):
        fp_exp_bit_mask = torch.tensor([(1 << MANTISSA_EXPONENT_SIZE_DTYPE[self.get_unpack_float_dtype()]) >> 1],
                                       dtype=torch.int32, device=self.device)
        if self.is_signed_format():
            fp_sign_mask = torch.tensor([self.get_packed_format_sign_mask()], dtype=torch.int32, device=self.device)
            fp_sign_mask.bitwise_left_shift_(
                MANTISSA_SIZE_DTYPE[self.get_unpack_float_dtype()] - self.get_mantissa_sizes())
            fp_exp_bit_mask.bitwise_or_(fp_sign_mask)
        return fp_exp_bit_mask

    def get_fp_unpack_scale(self):
        with torch.no_grad():
            scale_exp = 127.0 - self.get_exponent_bias().to(torch.float32).to(self.device)
            output_scale = 2.0 ** scale_exp
            return output_scale

    def get_fp_pack_scale(self):
        with torch.no_grad():
            scale_exp = - self.get_exponent_bias().to(torch.float32).to(self.device)
            output_scale = 2.0 ** scale_exp
            return output_scale

    def get_unpack_metadata(self):
        input_shift = self.unpack_exp_align_left_shift().to(torch.int16).flatten().to(self.device)
        exp_bit_mask = torch.tensor([((1 << self._exponent_size) - 1) << 7]).to(torch.int16).flatten().to(self.device)
        metadata = torch.stack([input_shift, exp_bit_mask], dim=-1).view(torch.int32).flatten()
        return metadata

    def get_exponent_sizes(self):
        return torch.tensor([self._exponent_size])

    def get_fp_max_biased_exponent(self):
        return (1 << self._exponent_size) - 1

    def set_exponent_bias(self, exponent_bias: torch.Tensor):
        self._exponent_bias = exponent_bias.clone().to(self.device)
        self.set_fp_min_exp()
        self.set_fp_max_abs()

    def get_dtype_exp_mask(self, dtype: torch.dtype) -> torch.Tensor:
        dtype_int_rep = INT_REPRESENTATION_DTYPE[dtype]

        dtype_exp_size = EXPONENT_SIZE_DTYPE[dtype]
        dtype_man_size = MANTISSA_SIZE_DTYPE[dtype]

        return torch.tensor([((1 << dtype_exp_size) - 1) << dtype_man_size], dtype=dtype_int_rep,
                            device=self.device)

    def set_fp_norm_output_masks(self):
        self._fp_norm_output_mask = {}
        for dtype in (torch.float32, torch.bfloat16):
            dtype_int_rep = INT_REPRESENTATION_DTYPE[dtype]
            dtype_man_size = MANTISSA_SIZE_DTYPE[dtype]
            dtype_exp_mask = torch.tensor([self.get_dtype_exp_mask(dtype)], dtype=dtype_int_rep, device=self.device)

            # Custom format's normalized mantissa bit mask
            fp_norm_mantissa_mask = (((1 << self._mantissa_size) - 1) << dtype_man_size) >> self._mantissa_size

            # Custom format's normalized mantissa bit mask (top M bits)
            fp_norm_mantissa_mask = torch.tensor([fp_norm_mantissa_mask], dtype=dtype_int_rep, device=self.device)

            # Custom format's normalized mantissa bit mask (top M bits)
            self._fp_norm_output_mask[dtype] = torch.bitwise_or(fp_norm_mantissa_mask, dtype_exp_mask)

    def set_fp_min_exp(self):
        # Smallest normal exponent
        fp_min_exp = (1.0 - self._exponent_bias.clone())

        # Custom format's smallest exponent
        if self._enable_denorm:
            fp_min_exp -= self._mantissa_size

        # Custom format's smallest exponent
        fp_min_abs = torch.tensor([2.0], dtype=torch.float32, device=self.device)
        self._fp_min_abs = fp_min_abs.pow(fp_min_exp)

    def get_fp_min_abs(self, dtype: torch.dtype) -> torch.Tensor:
        return self._fp_min_abs.clone().to(dtype)

    def get_mantissa_lsb_mask(self, input_dtype):
        dtype_man_size = MANTISSA_SIZE_DTYPE[input_dtype]
        dtype_int_rep = INT_REPRESENTATION_DTYPE[input_dtype]
        norm_man_lsb = dtype_man_size - self._mantissa_size
        return torch.tensor([1 << norm_man_lsb], dtype=dtype_int_rep, device=self.device)

    def get_mantissa(self):
        return self._mantissa_size

    def get_exponent(self):
        return self._exponent_size

    def get_exponent_bias(self):
        return self._exponent_bias.clone()

    def is_inf_enabled(self):
        return self._enable_inf

    def get_rounding_mode(self):
        return self._rounding_mode

    def get_fp_min_norm_value(self, dtype: torch.dtype):
        # Custom format's smallest normal exponent
        min_norm = (1 - self._exponent_bias.clone().to(self.device))
        two = torch.tensor([2.0], dtype=torch.float, device=self.device)
        return torch.pow(two, min_norm).to(dtype)

    def get_fp_pow2_man_recip(self, dtype: torch.dtype):
        # Custom format's smallest normal magnitude
        return torch.tensor([2.0 ** (-self._mantissa_size)], dtype=dtype, device=self.device)

    def get_fp_output_on_saturate(self) -> torch.Tensor:
        # Input format's INF
        fp_pos_inf = torch.tensor(float('inf'), dtype=torch.float32, device=self.device)

        # Custom format's magnitude on overflow
        return self._fp_max_abs if self._enable_saturate else fp_pos_inf

    def get_fp_max_abs(self):
        return self._fp_max_abs.clone()

    def set_fp_max_abs(self):
        dtype_int_rep = INT_REPRESENTATION_DTYPE[torch.float32]
        dtype_man_size = MANTISSA_SIZE_DTYPE[torch.float32]

        # Custom format's largest exponent
        fp_max_exp = -self._exponent_bias.clone() + (1 << self._exponent_size) - 1

        # Custom format's max exponent
        dtype_max_exp = torch.tensor([2.0], dtype=torch.float32, device=self.device)
        dtype_max_exp = torch.pow(dtype_max_exp, fp_max_exp).view(dtype_int_rep)

        if not self._enable_inf:
            # Custom format's normalized mantissa bit mask
            fp_norm_man_bit_mask = ((1 << self._mantissa_size) - 1) << (dtype_man_size - self._mantissa_size)

            # Custom format's normalized mantissa bit mask (top M bits)
            fp_norm_mantissa_mask = torch.tensor([fp_norm_man_bit_mask], dtype=dtype_int_rep, device=self.device)

            self._fp_max_abs = torch.bitwise_or(fp_norm_mantissa_mask, dtype_max_exp).view(torch.float32)
        else:
            # If INF is enabled or for block float the mantissa size is one less
            fp_denorm_mantissa_mask = 0
            if self._mantissa_size > 0:
                denorm_mantissa = self._mantissa_size - 1
                fp_denorm_mantissa_mask = ((1 << denorm_mantissa) - 1) << (dtype_man_size - denorm_mantissa)

            fp_denorm_mantissa_mask = torch.tensor([fp_denorm_mantissa_mask], dtype=dtype_int_rep,
                                                   device=self.device)
            self._fp_max_abs = torch.bitwise_or(fp_denorm_mantissa_mask, dtype_max_exp).view(torch.float32)

    def is_signed_format(self):
        return self._is_signed

    def get_num_sign_bits(self):
        return 1 if self._is_signed else 0

    def get_num_format_bits(self):
        return self._mantissa_size + self._exponent_size + self.get_num_sign_bits()

    def get_packed_dtype(self):
        return FORMAT_PACK_DTYPE[self.format_type]

    def unpack_exp_align_left_shift(self):
        return torch.tensor([MANTISSA_SIZE_DTYPE[self.get_unpack_float_dtype()] - self._mantissa_size],
                            dtype=torch.int32, device=self.device)

    def pack_exp_align_left_shift(self):
        if self.get_packed_dtype() == torch.int8:
            return torch.tensor([1 + self._mantissa_size], dtype=torch.int32, device=self.device)
        elif self.get_packed_dtype() == torch.int16:
            return torch.tensor([self._mantissa_size - 7], dtype=torch.int32, device=self.device)
        else:
            return torch.tensor([self._mantissa_size - 23], dtype=torch.int32, device=self.device)

    def get_unpack_int_dtype(self):
        if self._exponent_size <= 8 and self._mantissa_size <= 7:
            return torch.int16
        else:
            return torch.int32

    def get_unpack_float_dtype(self):
        if self.get_num_format_bits() <= 16 and self._mantissa_size <= 7:
            return torch.bfloat16
        else:
            return torch.float32

    @staticmethod
    def get_max_prng_output(dtype: torch.dtype):
        man_size = MANTISSA_SIZE_DTYPE[dtype]
        return (1 << man_size) - 1

    def get_fp_norm_output_mask(self, dtype: torch.dtype):
        return self._fp_norm_output_mask[dtype]

    def get_packed_format_sign_mask(self):
        if self._is_signed:
            return 1 << (self._mantissa_size + self._exponent_size)
        else:
            return 0

    def get_packed_inf_mask(self):
        inf_mask = torch.tensor([0], dtype=self.get_packed_dtype(), device=self.device)
        inf_mask = torch.bitwise_or(inf_mask, ((1 << (self._mantissa_size + self._exponent_size)) - 1))
        return inf_mask

    def get_packed_man_exp_mask(self):
        man_exp_size = (1 << (self._exponent_size + self._mantissa_size)) - 1
        return torch.tensor([man_exp_size], dtype=self.get_packed_dtype(), device=self.device)

    def apply_partition(self, tensor):
        partition_size = self.partition_size[:]
        # print(f'@FloatingPointQuantizer::apply_partition')
        #print(f'  partition_dims: {self.partition_dims}')
        #print(f'  partition_size: {partition_size}')
        #print(f'  tensor: shape={tensor.shape}')
        for idx in range(len(partition_size)):
            dim = self.partition_dims[idx]
            #print(f'    dim[{idx}] = {dim}')
            if partition_size[idx] == -1:
                partition_size[idx] = tensor.shape[dim]
            #print(f'    partition_size[{idx}] = {partition_size[idx]}')
            partition_size[idx] = min(partition_size[idx], tensor.shape[dim])

        self.tensor_shape = tensor.shape
        for idx, dim in enumerate(self.partition_dims):
            padding = tensor.shape[dim] - (tensor.shape[dim] // partition_size[idx]) * partition_size[idx]
            split_weights = list(torch.split(tensor, partition_size[idx], dim=dim))
            if padding != 0:
                padding_shape = list(split_weights[-1].shape)
                padding_shape[dim] = partition_size[idx] - padding
                zero_pad = torch.zeros(padding_shape, dtype=tensor.dtype, device=split_weights[-1].device)
                split_weights[-1] = torch.cat([split_weights[-1], zero_pad], dim=dim)

            tensor = torch.stack(split_weights, dim)
            tensor = torch.movedim(tensor, dim + 1, -1)
        # print(f'  tensor: {self.tensor_shape} -> {tensor.shape}')
        return tensor

    def inverse_partition(self, tensor: torch.Tensor) -> torch.Tensor:
        for dim in reversed(self.partition_dims):
            tensor = torch.movedim(tensor, -1, dim + 1)
            tensor = tensor.flatten(dim, dim + 1)
            tensor = torch.split(tensor, self.tensor_shape[dim], dim=dim)[0]  # If padded, remove padding
        assert tensor.shape == self.tensor_shape
        return tensor.contiguous()

    def quantize(self, input: torch.Tensor) -> torch.Tensor:
        self.set_device(input.device)

        input = self.apply_partition(input)

        if not self.quantization_dims:
            max_abs = torch.max(input.abs())
        else:
            max_abs = input.abs()
            for dim in self.quantization_dims:
                max_abs, _ = torch.max(max_abs, dim=dim, keepdim=True)
        bias = torch.where(torch.ne(max_abs, 0.0),
                           self.get_fp_max_biased_exponent() - torch.floor(torch.log2(max_abs)),
                           torch.tensor([127], dtype=torch.float32, device=max_abs.device))
        self.set_exponent_bias(bias)

        cast_obj = self

        class TensorQuantizerOp(autograd.Function):
            @staticmethod
            def forward(ctx, input: torch.Tensor, rand_bits: Optional[torch.Tensor] = None):
                dtype_int_rep = INT_REPRESENTATION_DTYPE[input.dtype]

                if cast_obj.is_signed_format():
                    input_abs = torch.abs(input).view(dtype_int_rep)
                else:
                    input_abs = torch.relu(input).view(dtype_int_rep)

                dtype_exp_mask = cast_obj.get_dtype_exp_mask(input.dtype).to(input.device)

                # Extract exponent
                exp_vec = torch.bitwise_and(input_abs.view(dtype_int_rep), dtype_exp_mask)
                exp_vec = exp_vec.view(input.dtype)

                output_mask = cast_obj.get_fp_norm_output_mask(exp_vec.dtype).to(input.device)

                is_denorm = torch.empty_like(input_abs, dtype=torch.bool, device=cast_obj.device)
                if cast_obj._enable_denorm:
                    # For denormals the mantissa bits to retain to ones
                    fp_half_min_value = cast_obj.get_fp_min_abs(dtype=exp_vec.dtype) / 2.0
                    denorm_mask = exp_vec - fp_half_min_value.to(input.device)

                    # For denormals add the exponent field bits
                    denorm_mask = torch.bitwise_or(denorm_mask.view(dtype_int_rep), dtype_exp_mask)

                    # Is input value a denorm?
                    fp_min_norm = cast_obj.get_fp_min_norm_value(exp_vec.dtype)
                    is_denorm = torch.lt(exp_vec, fp_min_norm)

                    # Set correct mask for normals and denormals
                    output_mask = torch.where(is_denorm, denorm_mask, output_mask)

                output_mask = torch.where(torch.lt(exp_vec, cast_obj.get_fp_min_abs(exp_vec.dtype)),
                                          0,
                                          output_mask)

                # Apply mask to input [abs] to truncate mantissa
                output = torch.bitwise_and(input_abs.view(dtype_int_rep), output_mask).view(input.dtype)

                exp_vec = torch.bitwise_and(output.view(dtype_int_rep), dtype_exp_mask)
                exp_vec = exp_vec.view(input.dtype)

                # Calculate the correction: determine if we add an LSB to the truncated mantissa
                if cast_obj.get_rounding_mode() == RoundingMode.SR:
                    # Get the bit mask for the truncated bit and or the exponent field
                    truncate_mask = torch.bitwise_or(torch.bitwise_not(output_mask), dtype_exp_mask)

                    # Apply truncate mask to input, this will have the truncated bits plus the exponent field
                    error = torch.bitwise_and(input_abs.view(dtype_int_rep), truncate_mask).view(input.dtype)

                    # Subtract the input's exponent
                    error = error - exp_vec

                    # Generate uniformly distributed bits: worst cast is we loose all mantissa bits
                    if rand_bits is None:
                        rand_bits = torch.randint(0, cast_obj.get_max_prng_output(input.dtype), size=input.size(),
                                                  dtype=dtype_int_rep)

                    # Keep as many bits as are truncated
                    correction = torch.logical_and(rand_bits, truncate_mask)

                    # To convert random bits to FLP and OR the input's exponent
                    rnd_exp_max = torch.max(exp_vec, cast_obj.get_fp_min_abs(exp_vec.dtype))

                    # To convert random bits to FLP we or the input's exponent
                    correction = torch.logical_or(correction, rnd_exp_max.view(dtype_int_rep)).view(input.dtype)

                    # Add truncation error to stochastic correction
                    correction = correction + error

                    # Correction should correspond to the output's mantissa LSB
                    correction = torch.logical_and(correction.view(dtype_int_rep), output_mask).view(input.dtype)

                    # Subtract the input's exponent
                    correction = correction - rnd_exp_max

                    # Apply correction
                    output += correction
                elif cast_obj.get_rounding_mode() != RoundingMode.RZ:
                    # The correction magnitude is equal to the mantissa LSB
                    fp_pwr2_man_recip = cast_obj.get_fp_pow2_man_recip(exp_vec.dtype)

                    correction = torch.maximum(exp_vec * fp_pwr2_man_recip, cast_obj.get_fp_min_abs(exp_vec.dtype))

                    if cast_obj.get_rounding_mode() == RoundingMode.RU:
                        # When truncating the mantissa negative values will ceil but not positive values!!
                        correction = torch.where(torch.gt(input, 0.0), correction, 0)

                        output += correction
                    elif cast_obj.get_rounding_mode() == RoundingMode.RD:
                        # When truncating the mantissa positive values will floor but not negative values!!
                        correction = torch.where(torch.lt(input, 0.0), correction, 0)

                        fp_half_min_value = cast_obj.get_fp_min_abs(dtype=exp_vec.dtype) / 2.0
                        correction = torch.where(torch.gt(input, fp_half_min_value), correction, 0)

                        output -= correction
                    else:
                        # For RN correction will depend on the truncation error
                        truncate_mask = torch.bitwise_or(torch.bitwise_not(output_mask),
                                                         cast_obj.get_dtype_exp_mask(input.dtype))

                        # For RN correction depends on the truncation error: apply truncate mask and include exponent
                        error = torch.bitwise_and(input_abs.view(dtype_int_rep), truncate_mask)
                        error = error.view(input.dtype)

                        # Subtract exponent to get truncate error
                        error = error - exp_vec

                        # Custom format's normalized mantissa LSB

                        odd_lsb_mask = cast_obj.get_mantissa_lsb_mask(input.dtype)
                        # Custom format's normalized mantissa LSB
                        odd_lsb_mask = torch.bitwise_or(odd_lsb_mask,
                                                        cast_obj.get_dtype_exp_mask(exp_vec.dtype))

                        # Find mantissa LSB
                        if cast_obj._enable_denorm:
                            # For denormals, the mantissa LSB will correspond to the smallest denorm
                            fp_min_abs = cast_obj.get_fp_min_abs(exp_vec.dtype)
                            fp_denorm_man_lsb_mask = cast_obj.get_fp_min_abs(exp_vec.dtype) + exp_vec

                            # Combine LSB mask and exponent field mask
                            fp_denorm_man_lsb_mask = torch.bitwise_or(fp_denorm_man_lsb_mask.view(dtype_int_rep),
                                                                      cast_obj.get_dtype_exp_mask(exp_vec.dtype))

                            # Combine masks
                            odd_lsb_mask = torch.where(is_denorm, fp_denorm_man_lsb_mask, odd_lsb_mask)

                        # Apply LSB mask: if LSB is set this will correspond to its [FLP] value otherwise it's 0
                        odd_lsb_check = torch.bitwise_and(input_abs.view(dtype_int_rep), odd_lsb_mask)
                        odd_lsb_check = odd_lsb_check.view(input.dtype) - exp_vec

                        # Check for ties: (half the LSB)
                        tie_check = torch.eq(error, correction / 2.0)

                        # Set correction for ties:
                        if cast_obj.get_rounding_mode() == RoundingMode.RTNE:
                            # RTNE: if LSB is set we add an LSB
                            tie_check = torch.logical_and(tie_check, torch.ne(odd_lsb_check, 0.0))
                        else:
                            # RTNO: if LSB is not set we add an LSB
                            tie_check = torch.logical_and(tie_check, torch.eq(odd_lsb_check, 0.0))

                        # Combine conditions add and LSB: ties or truncation error greater than half and LSB
                        condition = torch.gt(error, correction / 2.0)
                        condition = torch.logical_or(tie_check, condition)

                        # Apply correction
                        correction = torch.where(condition, correction, 0.0)
                        output += torch.where(condition, correction, 0.0)

                # Custom format's maximum magnitude
                fp_max_abs = cast_obj.get_fp_max_abs().to(input.dtype)

                fp_output_on_saturate = cast_obj.get_fp_output_on_saturate().to(input.dtype)

                # Saturate mantissa in the event of overflow
                output = torch.where(torch.gt(output, fp_max_abs), fp_output_on_saturate, output)

                # Copysign of input
                if cast_obj.is_signed_format():
                    output *= torch.sign(input)
                else:
                    output = torch.where(torch.lt(input, 0),
                                         0,
                                         output)
                return output

            @staticmethod
            def backward(ctx, *grad_output):
                return grad_output[0], None, None

        tensor = TensorQuantizerOp.apply(input)
        tensor = self.inverse_partition(tensor)

        return tensor

    def quantize_cpu(self, input: torch.Tensor) -> torch.Tensor:
        self.set_device(input.device)
        if not self.quantization_dims:
            max_abs = torch.max(input.abs())
        else:
            max_abs = input.abs()
            for dim in self.quantization_dims:
                max_abs, _ = torch.max(max_abs, dim=dim, keepdim=True)
        bias = torch.where(torch.ne(max_abs, 0.0),
                           self.get_fp_max_biased_exponent() - torch.floor(torch.log2(max_abs)),
                           torch.tensor([127], dtype=torch.float32, device=max_abs.device))
        self.set_exponent_bias(bias)

        cast_obj = self

        class TensorQuantizerOp(autograd.Function):
            @staticmethod
            def forward(ctx, input: torch.Tensor, rand_bits: Optional[torch.Tensor] = None):
                dtype_int_rep = INT_REPRESENTATION_DTYPE[input.dtype]
                if cast_obj._is_signed:
                    input_abs = torch.abs(input)
                else:
                    input_abs = torch.relu(input)

                fp_min_norm = cast_obj.get_fp_min_norm_value(input.dtype)
                is_denorm = torch.lt(input_abs, fp_min_norm)
                input_abs = torch.where(is_denorm, input_abs + fp_min_norm, input_abs)

                # Extract mantissa and exponent fields
                mantissa, exponent = torch.frexp(input_abs)
                mantissa *= 2.0 ** (1 + cast_obj._mantissa_size) # implicit + mantissa size

                # Calculate the correction: determine if we add an LSB to the truncated mantissa
                if cast_obj.get_rounding_mode() == RoundingMode.SR:
                    assert rand_bits is not None
                elif cast_obj.get_rounding_mode() == RoundingMode.RZ:
                    mantissa = torch.floor(mantissa)
                elif cast_obj.get_rounding_mode() == RoundingMode.RU:
                    mantissa = torch.where(torch.lt(input, 0.0),
                                           torch.floor(mantissa),
                                           torch.ceil(mantissa))
                elif cast_obj.get_rounding_mode() == RoundingMode.RD:
                    mantissa = torch.where(torch.lt(input, 0.0),
                                           torch.ceil(mantissa),
                                           torch.floor(mantissa))
                else:
                    mantissa_floor = torch.floor(mantissa)
                    mantissa_error = mantissa - mantissa_floor
                    correction = torch.where(torch.gt(mantissa_error, 0.5), 1.0, 0.0)
                    mantissa_lsb = torch.bitwise_and(mantissa_floor.to(dtype_int_rep), 1).to(input.dtype)
                    if cast_obj.get_rounding_mode() == RoundingMode.RTNE:
                        correction += torch.where(torch.eq(mantissa_floor, 0.5), mantissa_lsb, 0.0)
                    else:
                        correction += torch.where(torch.eq(mantissa_floor, 0.5), 1.0 - mantissa_lsb, 0.0)
                    mantissa = mantissa_floor + correction

                mantissa /= 2.0 ** (1 + cast_obj._mantissa_size)  # implicit + mantissa size
                output = torch.ldexp(mantissa, exponent)

                output = torch.where(is_denorm, output - fp_min_norm, output)

                # Custom format's maximum magnitude
                fp_max_abs = cast_obj.get_fp_max_abs().to(input.dtype)

                # flush input smaller than minimum
                fp_min_abs = cast_obj.get_fp_min_abs(input.dtype)
                output = torch.where(torch.lt(output, fp_min_abs), 0.0, output)

                # Saturate mantissa in the event of overflow
                fp_output_on_saturate = cast_obj.get_fp_output_on_saturate().to(input.dtype)
                output = torch.where(torch.gt(output, fp_max_abs), fp_output_on_saturate, output)

                # Copysign of input
                if cast_obj._is_signed:
                    output *= torch.sign(input)

                return output


            @staticmethod
            def backward(ctx, *grad_output):
                return grad_output[0], None

        return TensorQuantizerOp.apply(input)

    def pack(self, input: torch.Tensor) -> torch.Tensor:
        cast_obj = self

        class TensorPackOp(autograd.Function):
            @staticmethod
            def forward(ctx, input: torch.Tensor):
                input_abs = torch.abs(input.float())
                dtype_int_rep = INT_REPRESENTATION_DTYPE[input_abs.dtype]

                is_inf = None
                if cast_obj.is_inf_enabled():
                    is_inf = torch.isinf(input_abs)
                    input_abs = torch.where(is_inf, 0, input_abs)

                packed_dtype = cast_obj.get_packed_dtype()

                fp_min_norm = cast_obj.get_fp_min_norm_value(input.dtype)

                is_denorm = torch.empty_like(input_abs, dtype=torch.bool, device=cast_obj.device)
                input_all_norm = input_abs
                if cast_obj._enable_denorm:
                    is_denorm = torch.lt(input_abs, fp_min_norm)
                    input_all_norm = torch.where(is_denorm, input_abs + fp_min_norm, input_abs)

                input_all_norm *= 2.0 ** (cast_obj.get_exponent_bias() + 1)

                exp_align_sh = cast_obj.pack_exp_align_left_shift()
                if exp_align_sh > 0:
                    input_all_norm = torch.bitwise_left_shift(input_all_norm.view(dtype_int_rep), exp_align_sh)
                else:
                    input_all_norm = torch.bitwise_right_shift(input_all_norm.view(dtype_int_rep), -exp_align_sh)

                input_shape = input_all_norm.shape
                stride = input_all_norm.dtype.itemsize // packed_dtype.itemsize
                input_all_norm = input_all_norm.flatten().view(packed_dtype)
                input_all_norm = input_all_norm.reshape([-1, stride])
                input_all_norm = input_all_norm[:, -1].reshape(input_shape)
                input_all_norm = torch.bitwise_and(input_all_norm, cast_obj.get_packed_man_exp_mask())

                if cast_obj._enable_denorm:
                    input_all_norm = torch.where(is_denorm,
                                                 torch.bitwise_and(input_all_norm,
                                                                   (1 << cast_obj._mantissa_size) - 1),
                                                 input_all_norm)

                output = input_all_norm
                if cast_obj.is_inf_enabled():
                    output = torch.where(is_inf, cast_obj.get_packed_inf_mask(), output)

                if cast_obj.is_signed_format():
                    sign_bit_mask = cast_obj.get_packed_format_sign_mask()
                    output = torch.where(torch.lt(input, 0.0),
                                         torch.bitwise_or(output, sign_bit_mask),
                                         output)
                return output

            @staticmethod
            def backward(ctx, *grad_output):
                return grad_output[0]

        tensor = self.apply_partition(input)
        tensor = TensorPackOp.apply(tensor)
        tensor = self.inverse_partition(tensor)

        return tensor

    def pack_fp4(self, input: torch.Tensor) -> torch.Tensor:
        tensor = self.pack(input)
        shape = tensor.shape[:-1] + (-1, 2)
        tensor = tensor.view(shape)
        tensor_l = tensor[..., 0]
        tensor_u = tensor[..., 1].bitwise_left_shift(4)
        return torch.bitwise_or(tensor_l, tensor_u)

    def unpack(self, input: torch.Tensor) -> torch.Tensor:
        cast_obj = self

        class TensorUnpackOp(autograd.Function):
            @staticmethod
            def forward(ctx, input: torch.Tensor):
                unpack_int_dtype = cast_obj.get_unpack_int_dtype()
                sign_bit_mask = cast_obj.get_packed_format_sign_mask()
                man_exp_bit_mask = sign_bit_mask - 1

                if cast_obj.is_signed_format():
                    input_abs = torch.bitwise_and(input, man_exp_bit_mask)
                else:
                    input_abs = input

                is_inf = torch.empty_like(input_abs, dtype=torch.bool, device=cast_obj.device)
                if cast_obj.is_inf_enabled():
                    is_inf = torch.eq(input_abs, cast_obj.get_packed_inf_mask())
                    input_abs = torch.where(is_inf, 0, input_abs)

                is_denorm = torch.bitwise_and(input_abs, ~((1 << cast_obj._mantissa_size) - 1))
                is_denorm = torch.eq(is_denorm, 0)
                if cast_obj._enable_denorm:
                    input_abs = torch.where(is_denorm,
                                            torch.bitwise_or(input_abs, 1 << cast_obj._mantissa_size),
                                            input_abs)
                if unpack_int_dtype != input_abs.dtype:
                    input_shape = input_abs.shape
                    input_abs = input_abs.flatten().unsqueeze(-1)
                    input_abs = torch.concat([input_abs, torch.zeros_like(input_abs)], dim=-1)
                    input_abs = input_abs.reshape([-1]).view(unpack_int_dtype).reshape(input_shape)

                exp_align_lsh = cast_obj.unpack_exp_align_left_shift()
                input_abs = torch.bitwise_left_shift(input_abs, exp_align_lsh).to(unpack_int_dtype)

                unpack_fp_dtype = cast_obj.get_unpack_float_dtype()
                fp_exp_msb_mask = (1 << MANTISSA_EXPONENT_SIZE_DTYPE[unpack_fp_dtype]) >> 1
                input_abs = torch.bitwise_or(input_abs, fp_exp_msb_mask).view(unpack_fp_dtype)

                input_abs *= 2.0 ** (-cast_obj._exponent_bias.clone() - 1)

                if cast_obj._enable_denorm:
                    fp_min_norm = cast_obj.get_fp_min_norm_value(unpack_fp_dtype)
                    input_abs = torch.where(is_denorm, input_abs - fp_min_norm, input_abs)

                if cast_obj.is_inf_enabled():
                    input_abs = torch.where(is_inf,
                                            torch.tensor(float('inf'), dtype=input_abs.dtype,
                                                         device=cast_obj.device),
                                            input_abs)

                output = input_abs
                if cast_obj.is_signed_format():
                    output = torch.where(torch.eq(torch.bitwise_and(input, sign_bit_mask), 0),
                                         output,
                                         -1.0 * output)

                return output

            @staticmethod
            def backward(ctx, *grad_output):
                return grad_output[0]

        tensor = self.apply_partition(input)
        tensor = TensorUnpackOp.apply(tensor)
        tensor = self.inverse_partition(tensor)

        return tensor


def quantize(tensor, fp_quantizer, qnt_dtype, enable_tse=True, is_fp4=False):
    scale = None
    snr = None

    if tensor.ndim > 2:
        q_tensor = []
        qnt_scale = []

        for t in torch.split(tensor, 1, dim=0):
            qt, scale, _ = quantize(t.squeeze(0), fp_quantizer, qnt_dtype, enable_tse, is_fp4)
            q_tensor.append(qt)
            if scale is not None:
                qnt_scale.append(scale)
        if qnt_dtype == torch.float8_e4m3fn or qnt_dtype == torch.float8_e5m2:
            t_qnt = torch.stack([t.view(torch.int8) for t in q_tensor], dim=0).view(qnt_dtype)
        else:
            t_qnt = torch.stack(q_tensor, dim=0)

        if qnt_scale:
            scale = torch.stack(qnt_scale, dim=0)
    else:
        t_qnt = fp_quantizer.quantize(tensor)

        err = (tensor.float() - t_qnt.float()).square().mean()
        sig = tensor.float().square().mean()
        if err.item() == 0.0:
            err += sig / (2 ** 25)
        snr = (sig / err).log2().item()

        if qnt_dtype == torch.bfloat16:
            t_qnt = t_qnt.to(torch.bfloat16)
        else:
            if is_fp4:
                t_qnt = fp_quantizer.pack_fp4(t_qnt)
                if enable_tse:
                    scale = fp_quantizer.get_exponent_bias().to(torch.int8).flatten()
                else:
                    scale = (126 - fp_quantizer.get_exponent_bias().to(torch.uint8)).squeeze(-1).squeeze(-1)
            else:
                t_qnt = fp_quantizer.pack(t_qnt).view(qnt_dtype)
                if qnt_dtype == torch.int8:
                    scale = fp_quantizer.get_fp_unpack_scale().to(torch.bfloat16).flatten()
                else:
                    scale = fp_quantizer.get_exponent_bias().to(torch.int8).flatten()

    return t_qnt, scale, snr


def get_available_gpu():
    for i in range(torch.cuda.device_count()):
        # Try to allocate a small tensor to check if GPU is usable
        try:
            with torch.cuda.device(i):
                # torch.cuda.mem_get_info(i)  # (free, total)
                free, total = torch.cuda.mem_get_info(i)
                if free > 0.99 * total:  # at least 50% free
                    return torch.device(f"cuda:{i}")
        except Exception:
            continue
    return torch.device("cpu")


def main(cmdline_args):
    parser = get_parser()
    args = parser.parse_args(cmdline_args)
    print(parser.description)
    print(args)

    skip_layers = []
    if args.skip_layers:
        skip_layers = [int(item) for item in args.skip_layers.split(',')]

    checkpoint_dir = args.ckpt_load_path
    if args.checkpoints:
        safetensor_json_name = f"model.safetensors.index.{args.checkpoints}.json"
        checkpoints = [f'{args.checkpoints}.safetensors']
    else:
        safetensor_json_name = f"model.safetensors.index.json"
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.safetensors')]

    print(f'checkpoints={checkpoints}')

    partition_size = [-1, -1]
    if args.partition_size:
        partition_size = [int(item) for item in args.partition_size.split(',')]

    os.makedirs(args.ckpt_store_path, exist_ok=True)

    device = str(get_available_gpu())#'cuda' if torch.cuda.is_available() else 'cpu'

    try:
        with open(args.quantization_config, 'r') as fp:
            quantization_config = json.load(fp)
    except:
        quantization_config = {}

    mantissa_size = quantization_config.get('mantissa_size', 1)
    exponent_size = quantization_config.get('exponent_size', 2)
    enable_inf = quantization_config.get('enable_inf', False)
    is_signed=quantization_config.get('is_signed', True)
    enable_denorm=quantization_config.get('enable_denorm', True)
    rounding_mode=quantization_config.get('rounding_mode', str(args.rounding_mode))
    enable_saturate=quantization_config.get('enable_saturate', True)
    fp_quantizer = FloatingPointQuantizer(mantissa_size=mantissa_size,
                                          exponent_size=exponent_size,
                                          enable_inf=enable_inf,
                                          is_signed=is_signed,
                                          enable_denorm=enable_denorm,
                                          rounding_mode=rounding_mode,
                                          enable_saturate=enable_saturate,
                                          partition_size=partition_size,
                                          dims=[0, 1])

    start_time = time.time()

    # 1 GB = 1024 * 1024 * 1024 bytes
    MAX_SHARD_BYTES = int(4 * 1024 * 1024 * 1024)

    for f in sorted(checkpoints):
        print(f'checkpoint_file = {checkpoint_dir}/{f}')

        pl_sd = st.load_file(f'{checkpoint_dir}/{f}', device=device)
        if args.dequant_fp4:
            current_shard_bytes = 0
            shard_index = 1
            match = re.search(r"model-(\d+)-of-(\d+)\.safetensors", f)

            current_num = match.group(1)
            total_num = match.group(2)

            pl_sd_out = {}
            for key, t in pl_sd.items():
                if 'scale' in key:
                    continue
                elif 'packed' in key and t.dtype == torch.uint8:
                    print(f'    processing {key}')
                    scale_key = key.replace('packed', 'scale')
                    scale = pl_sd[scale_key].unsqueeze(-1).to(torch.int16).bitwise_left_shift(7).view(torch.bfloat16)
                    mask_l = torch.tensor([15], dtype=torch.uint8, device=t.device)
                    mask_u = torch.tensor([240], dtype=torch.uint8, device=t.device)
                    t_l = t.bitwise_and(mask_l).bitwise_left_shift(4)
                    t_u = t.bitwise_and(mask_u)
                    t = torch.stack([t_l, t_u], dim=-1).flatten(-2, -1)
                    fp_dequantizer = FloatingPointQuantizer(partition_size=[-1, -1],
                                                            dims=[0, 1],
                                                            mantissa_size=5,
                                                            exponent_size=2,
                                                            enable_inf=False)
                    fp_dequantizer.set_exponent_bias(
                        torch.tensor([1.0], dtype=torch.float32, device=t.device))
                    t_dqnt = fp_dequantizer.unpack(t).to(torch.bfloat16).view(t.shape[0], -1, 32)
                    t_dqnt = (t_dqnt * scale).flatten(-2, -1).to(torch.bfloat16)
                    weight_key = key.replace('_packed', '')

                    print(f'        {key} -> {weight_key}')
                    print(f'        t(d={t.dtype}, s={t.shape}) -> t_dqnt(d={t_dqnt.dtype}, s={t_dqnt.shape})')
                    pl_sd_out[weight_key] = t_dqnt
                elif 'scale' not in key:
                    weight_key = key
                    pl_sd_out[weight_key] = t.to(torch.bfloat16)

                # Ensure tensor is contiguous to accurately measure memory size
                contiguous_tensor = pl_sd_out[weight_key].contiguous()
                # Compute exact storage size in bytes
                current_shard_bytes += contiguous_tensor.element_size() * contiguous_tensor.nelement()

                # If adding this tensor exceeds the shard limit, save the current shard
                if current_shard_bytes > MAX_SHARD_BYTES and pl_sd_out:
                    print(f'    saving sub-shard {shard_index}: {current_shard_bytes / 1024 / 1024 / 1024:.2f} GB')
                    new_name = f"model-{current_num}-{shard_index:03d}-of-{total_num}.safetensors"
                    st.save_file(pl_sd_out, os.path.join(args.ckpt_store_path, new_name))

                    shard_index += 1
                    pl_sd_out = {}
                    current_shard_bytes = 0

            # Save the final leftover shard
            if pl_sd_out:
                print(f'    saving sub-shard {shard_index}: {current_shard_bytes / 1024 / 1024 / 1024:.2f} GB')
                new_name = f"model-{current_num}-{shard_index:03d}-of-{total_num}.safetensors"
                st.save_file(pl_sd_out, os.path.join(args.ckpt_store_path, new_name))
        elif args.requantize_fp4:
            pack_gran = 32
            new_gran = args.requantize_granularity
            assert new_gran == -1 or (new_gran % pack_gran == 0 and new_gran >= pack_gran), \
                f"--requantize-granularity must be -1 (row-wise) or multiple of {pack_gran} >= {pack_gran}"
            print(f'    requantize: new_gran={new_gran}, pack_gran={pack_gran}')

            fp_dequantizer = FloatingPointQuantizer(
                partition_size=[-1, -1], dims=[0, 1],
                mantissa_size=5, exponent_size=2, enable_inf=False)
            fp_dequantizer.set_exponent_bias(
                torch.tensor([1.0], dtype=torch.float32, device=device))

            fp_rqnt = FloatingPointQuantizer(
                partition_size=[1, new_gran], dims=[0, 1],
                mantissa_size=mantissa_size, exponent_size=exponent_size,
                enable_inf=enable_inf, is_signed=is_signed,
                enable_denorm=enable_denorm, rounding_mode=rounding_mode,
                enable_saturate=enable_saturate)

            pl_sd_out = {}
            for key, t in pl_sd.items():
                if 'scale' in key:
                    continue
                elif 'packed' in key and t.dtype == torch.uint8:
                    print(f'    requantize {key}: {t.shape} {t.dtype}')
                    scale_key = key.replace('packed', 'scale')
                    orig_scale = pl_sd[scale_key]

                    # --- Dequantize FP4 packed → BF16 ---
                    scale_bf16 = orig_scale.unsqueeze(-1).to(torch.int16) \
                        .bitwise_left_shift(7).view(torch.bfloat16)
                    mask_l = torch.tensor([15], dtype=torch.uint8, device=t.device)
                    mask_u = torch.tensor([240], dtype=torch.uint8, device=t.device)
                    t_l = t.bitwise_and(mask_l).bitwise_left_shift(4)
                    t_u = t.bitwise_and(mask_u)
                    t_nibbles = torch.stack([t_l, t_u], dim=-1).flatten(-2, -1)
                    t_dqnt = fp_dequantizer.unpack(t_nibbles).to(torch.bfloat16)
                    t_dqnt = t_dqnt.view(t.shape[0], -1, pack_gran)
                    t_dqnt = (t_dqnt * scale_bf16).flatten(-2, -1).to(torch.bfloat16)

                    # t is [out_dim, in_dim/2] → t_dqnt is [out_dim, in_dim]
                    in_dim = 2 * t.shape[-1]

                    # --- Quantize at new_gran and pack FP4 ---
                    w_repacked, scale, snr = quantize(t_dqnt, fp_rqnt, torch.int8, enable_tse=args.enable_tse, is_fp4=True)
                    w_repacked = w_repacked.view(torch.uint8)
                    print(f'        SNR = {snr:.2f} bits')

                    # Duplicate scale from new_gran blocks to pack_gran (32) blocks
                    effective_gran = in_dim if new_gran == -1 else new_gran
                    dup_ratio = effective_gran // pack_gran
                    if dup_ratio > 1:
                        scale = scale.repeat_interleave(dup_ratio, dim=-1)
                    scale = scale[..., :orig_scale.shape[-1]].contiguous()

                    pl_sd_out[key] = w_repacked
                    pl_sd_out[scale_key] = scale
                else:
                    pl_sd_out[key] = t

            st.save_file(pl_sd_out, os.path.join(args.ckpt_store_path, f))
        else:
            if args.enable_int8:
                qnt_dtype = torch.int8
            elif args.enable_fp8:
                if mantissa_size == 3:
                    qnt_dtype = torch.float8_e4m3fn
                elif mantissa_size == 2:
                    qnt_dtype = torch.float8_e5m2
                else:
                    raise NotImplementedError
            else:
                qnt_dtype = torch.bfloat16
            pl_sd_out = {}
            for key, t in pl_sd.items():
                if 'block_sparse_moe.experts.' in key and 'bias' not in key:
                    print(f'    processing {key}:')
                    tensor, scale, snr = quantize(t.clone(), fp_quantizer, qnt_dtype, enable_tse=args.enable_tse)
                    print(f'        snr = {snr:.2f} bits')

                    pl_sd_out[key] = tensor
                    if scale is not None:
                        scale = scale.flatten()
                        print(f'        tensor {tensor.shape} scale {scale.shape}')
                        if qnt_dtype == torch.int8:
                            zeropt_key = f'{key}.zeropt'
                            pl_sd_out[zeropt_key] = torch.zeros_like(scale, dtype=torch.int8)

                        scale = scale.to(device)
                        scale_key = f'{key}.scale'
                        pl_sd_out[scale_key] = scale
                else:
                    pl_sd_out[key] = t

            st.save_file(pl_sd_out, os.path.join(args.ckpt_store_path, f))

    end_time = time.time()
    print(f'    quantize_time={end_time - start_time}')
    return 0


if __name__ == '__main__':
    res = main(sys.argv[1:])
    exit(res)
