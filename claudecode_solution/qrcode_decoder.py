#!/usr/bin/env python3
"""
QR Code decoder using only stdlib + PIL + numpy.

Decodes QR codes from images. Supports versions 1-40.
"""

import os
import sys
import numpy as np
from PIL import Image

# ============================================================================
# GF(256) Arithmetic
# ============================================================================

# Primitive polynomial: x^8 + x^4 + x^3 + x^2 + 1 = 0x11D
_PRIMITIVE = 0x11D

def _gf_init_tables():
    exp = [0] * 512  # double length for easier multiplication
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        exp[i + 255] = x  # duplicate for convenience
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _PRIMITIVE
    exp[510] = exp[255]
    exp[511] = exp[256]
    return exp, log

GF_EXP, GF_LOG = _gf_init_tables()


def gf_add(a, b):
    return a ^ b


def gf_sub(a, b):
    return a ^ b


def gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return GF_EXP[GF_LOG[a] + GF_LOG[b]]


def gf_div(a, b):
    if b == 0:
        raise ZeroDivisionError("Division by zero in GF(256)")
    if a == 0:
        return 0
    return GF_EXP[(GF_LOG[a] - GF_LOG[b]) % 255]


def gf_pow(a, n):
    if a == 0:
        return 0
    return GF_EXP[(GF_LOG[a] * n) % 255]


def gf_inv(a):
    if a == 0:
        raise ZeroDivisionError("Inverse of zero in GF(256)")
    return GF_EXP[255 - GF_LOG[a]]


# ============================================================================
# Polynomial arithmetic over GF(256)
# ============================================================================

def _poly_scale(p, scalar):
    """Multiply polynomial p(x) by a scalar."""
    return [gf_mul(coef, scalar) for coef in p]


def _poly_add(p, q):
    """Add two polynomials (they are over GF(256), so just XOR coefficients)."""
    if len(p) > len(q):
        result = p[:]
        for i, coef in enumerate(q):
            result[i] ^= coef
        return result
    else:
        result = q[:]
        for i, coef in enumerate(p):
            result[i] ^= coef
        return result


def _poly_mul(p, q):
    """Multiply two polynomials over GF(256)."""
    result = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a != 0:
            for j, b in enumerate(q):
                if b != 0:
                    result[i + j] ^= gf_mul(a, b)
    return result


def _poly_eval(p, x):
    """Evaluate polynomial p at point x in GF(256) using Horner's method.

    p = [p_0, p_1, ..., p_{n-1}] represents p_0 + p_1*x + ... + p_{n-1}*x^{n-1}
    """
    n = len(p)
    if n == 0:
        return 0
    y = p[n - 1]
    for i in range(n - 2, -1, -1):
        y = gf_mul(y, x) ^ p[i]
    return y


def _poly_derivative(p):
    """Formal derivative of polynomial p."""
    # In GF(256), derivative: even terms drop out, odd terms get their power mod 2
    result = [0] * (len(p) - 1) if len(p) > 1 else [0]
    for i in range(1, len(p)):
        if i % 2 == 1:  # odd power term survives derivative
            result[i - 1] = p[i]
    return result


# ============================================================================
# Reed-Solomon Error Correction
# ============================================================================

# Generator polynomials for different numbers of ECC codewords
_GENERATOR_POLYS = {}  # cache: num_ecc -> generator polynomial


def _rs_generator_poly(n_ecc):
    """Generate Reed-Solomon generator polynomial.

    g(x) = ∏_{i=0}^{n_ecc-1} (x - α^i) = ∏ (x + α^i)
    Coefficients stored low-to-high: [g_0, g_1, ..., g_{n_ecc}], g_{n_ecc}=1
    """
    if n_ecc in _GENERATOR_POLYS:
        return _GENERATOR_POLYS[n_ecc]

    g = [1]
    for i in range(n_ecc):
        # Factor (x + α^i) = α^i + 1*x, coefficients low-to-high: [α^i, 1]
        g = _poly_mul(g, [GF_EXP[i], 1])

    _GENERATOR_POLYS[n_ecc] = g
    return g


def _rs_encode(data, n_ecc):
    """Encode data with Reed-Solomon ECC.

    QR code format: data first, then ECC.
    c(x) = d_0 + d_1*x + ... + d_{k-1}*x^{k-1} + e_0*x^k + ... + e_{n_ecc-1}*x^{n-1}
    """
    gen = _rs_generator_poly(n_ecc)
    k = len(data)
    n = k + n_ecc

    # Compute d'(x) = d(x) * x^{n_ecc}
    # In coefficients: [0]*n_ecc + data (ECC positions first, then data)
    shifted = [0] * n_ecc + list(data)

    # Divide shifted by gen using polynomial long division
    # Cancel terms from highest degree to lowest
    for i in range(n - 1, n_ecc - 1, -1):
        coef = shifted[i]
        if coef != 0:
            # Subtract coef * gen * x^{i-n_ecc}
            # gen[0]*x^{i-n_ecc} + gen[1]*x^{i-n_ecc+1} + ... + gen[n_ecc]*x^{i}
            for j in range(len(gen)):
                shifted[i - n_ecc + j] ^= gf_mul(gen[j], coef)

    ecc = shifted[:n_ecc]
    return list(data) + ecc


def _rs_calc_syndromes(msg, n_ecc):
    """Calculate syndromes for the received message.

    S_i = msg(α^i) for i = 0, ..., n_ecc-1
    """
    syndromes = [0] * n_ecc
    for i in range(n_ecc):
        syndromes[i] = _poly_eval(msg, GF_EXP[i])
    return syndromes


def _rs_find_error_locator(syndromes, n_ecc):
    """Berlekamp-Massey algorithm to find the error locator polynomial.

    Returns the error locator polynomial Λ(x).
    """
    # Initialize
    locator = [1]  # Λ(x) = 1
    old_locator = [1]

    for i in range(n_ecc):
        # Compute discrepancy δ = S_i + Σ Λ_j * S_{i-j}
        delta = syndromes[i]
        for j in range(1, min(len(locator), i + 1)):
            delta ^= gf_mul(locator[j], syndromes[i - j])

        # Multiply old_locator by x (prepend 0 for low-to-high coefficients)
        old_locator.insert(0, 0)

        if delta != 0:
            if len(old_locator) > len(locator):
                # Save current locator as new old_locator (scaled by 1/delta)
                new_locator = _poly_scale(old_locator, delta)
                old_locator = _poly_scale(locator, gf_inv(delta))
                locator = new_locator

            # locator = locator + delta * old_locator
            locator = _poly_add(locator, _poly_scale(old_locator, delta))

    # Remove leading zeros
    while len(locator) > 1 and locator[-1] == 0:
        locator.pop()

    return locator


def _rs_find_errors(locator, n):
    """Chien search: find error positions.

    Returns list of error positions (0-indexed from the coefficient order).
    Λ(α^{-i}) = 0 means position i has an error.
    """
    error_positions = []
    for i in range(n):
        if _poly_eval(locator, gf_inv(GF_EXP[i])) == 0:
            error_positions.append(i)
    return error_positions


def _rs_correct_errors(message, error_positions, syndromes, locator):
    """Forney algorithm: compute error magnitudes and correct errors.

    Returns the corrected message.
    """
    n = len(message)

    # Compute error evaluator polynomial Ω(x) = S(x) * Λ(x) mod x^{2t}
    syndrome_poly = [0] * (len(syndromes) + 1)
    syndrome_poly[0] = 1  # S(x) = 1 + S_1*x + S_2*x^2 + ...
    # Actually: Ω(x) ≡ S(x)Λ(x) mod x^{n_ecc}
    # where S(x) = S_0 + S_1*x + S_2*x^2 + ...
    # Wait, let me redefine:
    # The syndrome polynomial S(x) = Σ S_i * x^i for i=0..n_ecc-1
    # Ω(x) = S(x) * Λ(x) mod x^{n_ecc}

    S = [0] + syndromes  # S[0] = 0, S[1] = S_0, S[2] = S_1, ...
    # Actually, S(x) = Σ_{i=0}^{n_ecc-1} S_i * x^i
    # Let's just use S_poly = syndromes (as coefficients)
    S_poly = syndromes[:]

    omega = _poly_mul(S_poly, locator)
    # Truncate to degree < n_ecc
    omega = omega[:min(len(omega), len(syndromes))]

    # Derivative of locator
    locator_deriv = _poly_derivative(locator)

    result = message[:]

    for pos in error_positions:
        # Error position in terms of α^{pos}
        xi = GF_EXP[pos]
        xi_inv = gf_inv(xi)

        # Error magnitude: e_i = xi * Ω(xi^{-1}) / Λ'(xi^{-1})
        omega_val = _poly_eval(omega, xi_inv)
        deriv_val = _poly_eval(locator_deriv, xi_inv)

        if deriv_val == 0:
            continue  # Can't compute, skip

        error_magnitude = gf_div(gf_mul(xi, omega_val), deriv_val)
        result[pos] = gf_sub(result[pos], error_magnitude)

    return result


def rs_decode(msg_ecc_first, n_ecc):
    """Decode Reed-Solomon encoded data.

    Args:
        msg_ecc_first: list of bytes in [ECC, DATA] format
        n_ecc: number of error correction bytes

    Returns:
        list of corrected data bytes (DATA only, ECC stripped), or None on failure
    """
    data = msg_ecc_first[:]

    syndromes = _rs_calc_syndromes(data, n_ecc)

    if all(s == 0 for s in syndromes):
        # No errors: return data part (after ECC)
        return data[n_ecc:] if n_ecc > 0 else data[:]

    locator = _rs_find_error_locator(syndromes, n_ecc)

    error_positions = _rs_find_errors(locator, len(data))

    n_errors = len(error_positions)
    if n_errors == 0 or n_errors > len(locator) - 1:
        return None

    corrected = _rs_correct_errors(data, error_positions, syndromes, locator)

    if corrected is not None:
        syndromes2 = _rs_calc_syndromes(corrected, n_ecc)
        if not all(s == 0 for s in syndromes2):
            return None

    return corrected[n_ecc:] if n_ecc > 0 else corrected[:]


# ============================================================================
# QR Code Constants
# ============================================================================

# Error correction level indicators
ECL_L = 0  # ~7%
ECL_M = 1  # ~15%
ECL_Q = 2  # ~25%
ECL_H = 3  # ~30%

# ECC codewords per block for each version and ECL
# Format: ECC_BLOCKS[version][ecl] = (total_codewords, ecc_per_block, num_blocks_1, data_per_block_1, num_blocks_2, data_per_block_2)
# version is 1-indexed
ECC_BLOCKS = {
    1:  {ECL_L: (26, 7, 1, 19, 0, 0), ECL_M: (26, 10, 1, 16, 0, 0),
         ECL_Q: (26, 13, 1, 13, 0, 0), ECL_H: (26, 17, 1, 9, 0, 0)},
    2:  {ECL_L: (44, 10, 1, 34, 0, 0), ECL_M: (44, 16, 1, 28, 0, 0),
         ECL_Q: (44, 22, 1, 22, 0, 0), ECL_H: (44, 28, 1, 16, 0, 0)},
    3:  {ECL_L: (70, 15, 1, 55, 0, 0), ECL_M: (70, 26, 1, 44, 0, 0),
         ECL_Q: (70, 18, 2, 17, 0, 0), ECL_H: (70, 22, 2, 13, 0, 0)},
    4:  {ECL_L: (100, 20, 1, 80, 0, 0), ECL_M: (100, 18, 2, 32, 0, 0),
         ECL_Q: (100, 26, 2, 24, 0, 0), ECL_H: (100, 16, 4, 9, 0, 0)},
    5:  {ECL_L: (134, 26, 1, 108, 0, 0), ECL_M: (134, 24, 2, 43, 0, 0),
         ECL_Q: (134, 18, 2, 15, 2, 16), ECL_H: (134, 22, 2, 11, 2, 12)},
    6:  {ECL_L: (172, 18, 2, 68, 0, 0), ECL_M: (172, 16, 4, 27, 0, 0),
         ECL_Q: (172, 24, 4, 19, 0, 0), ECL_H: (172, 28, 4, 15, 0, 0)},
    7:  {ECL_L: (196, 20, 2, 78, 0, 0), ECL_M: (196, 18, 4, 31, 0, 0),
         ECL_Q: (196, 18, 2, 14, 4, 15), ECL_H: (196, 26, 4, 13, 1, 14)},
    8:  {ECL_L: (242, 24, 2, 97, 0, 0), ECL_M: (242, 22, 2, 38, 2, 39),
         ECL_Q: (242, 22, 4, 18, 2, 19), ECL_H: (242, 26, 4, 14, 2, 15)},
    9:  {ECL_L: (292, 30, 2, 116, 0, 0), ECL_M: (292, 22, 3, 36, 2, 37),
         ECL_Q: (292, 20, 4, 16, 4, 17), ECL_H: (292, 24, 4, 12, 4, 13)},
    10: {ECL_L: (346, 18, 2, 68, 2, 69), ECL_M: (346, 26, 4, 43, 1, 44),
         ECL_Q: (346, 24, 6, 19, 2, 20), ECL_H: (346, 28, 6, 15, 2, 16)},
    11: {ECL_L: (404, 20, 4, 81, 0, 0), ECL_M: (404, 30, 1, 50, 4, 51),
         ECL_Q: (404, 28, 4, 22, 4, 23), ECL_H: (404, 24, 3, 12, 8, 13)},
    12: {ECL_L: (466, 24, 2, 92, 2, 93), ECL_M: (466, 22, 6, 36, 2, 37),
         ECL_Q: (466, 26, 4, 20, 6, 21), ECL_H: (466, 28, 7, 14, 4, 15)},
    13: {ECL_L: (532, 26, 4, 107, 0, 0), ECL_M: (532, 22, 8, 37, 1, 38),
         ECL_Q: (532, 24, 8, 20, 4, 21), ECL_H: (532, 22, 12, 11, 4, 12)},
    14: {ECL_L: (581, 30, 3, 115, 1, 116), ECL_M: (581, 24, 4, 40, 5, 41),
         ECL_Q: (581, 20, 11, 16, 5, 17), ECL_H: (581, 24, 11, 12, 5, 13)},
    15: {ECL_L: (655, 22, 5, 87, 1, 88), ECL_M: (655, 24, 5, 41, 5, 42),
         ECL_Q: (655, 30, 5, 24, 7, 25), ECL_H: (655, 24, 11, 12, 7, 13)},
    16: {ECL_L: (733, 24, 5, 98, 1, 99), ECL_M: (733, 28, 7, 45, 3, 46),
         ECL_Q: (733, 24, 15, 19, 2, 20), ECL_H: (733, 30, 3, 15, 13, 16)},
    17: {ECL_L: (815, 28, 1, 107, 5, 108), ECL_M: (815, 28, 10, 46, 1, 47),
         ECL_Q: (815, 28, 1, 22, 15, 23), ECL_H: (815, 28, 2, 14, 17, 15)},
    18: {ECL_L: (901, 30, 5, 120, 1, 121), ECL_M: (901, 26, 9, 43, 4, 44),
         ECL_Q: (901, 28, 17, 22, 1, 23), ECL_H: (901, 28, 2, 14, 19, 15)},
    19: {ECL_L: (991, 28, 3, 113, 4, 114), ECL_M: (991, 26, 3, 44, 11, 45),
         ECL_Q: (991, 26, 17, 21, 4, 22), ECL_H: (991, 26, 9, 13, 16, 14)},
    20: {ECL_L: (1085, 28, 3, 107, 5, 108), ECL_M: (1085, 26, 3, 41, 13, 42),
         ECL_Q: (1085, 30, 15, 24, 5, 25), ECL_H: (1085, 28, 15, 15, 10, 16)},
    21: {ECL_L: (1156, 28, 4, 116, 4, 117), ECL_M: (1156, 26, 17, 42, 0, 0),
         ECL_Q: (1156, 28, 17, 22, 6, 23), ECL_H: (1156, 30, 19, 16, 6, 17)},
    22: {ECL_L: (1258, 28, 2, 111, 7, 112), ECL_M: (1258, 28, 17, 46, 0, 0),
         ECL_Q: (1258, 30, 7, 24, 16, 25), ECL_H: (1258, 24, 34, 13, 0, 0)},
    23: {ECL_L: (1364, 30, 4, 121, 5, 122), ECL_M: (1364, 28, 4, 47, 14, 48),
         ECL_Q: (1364, 30, 11, 24, 14, 25), ECL_H: (1364, 30, 16, 15, 14, 16)},
    24: {ECL_L: (1474, 30, 6, 117, 4, 118), ECL_M: (1474, 28, 6, 45, 14, 46),
         ECL_Q: (1474, 30, 11, 24, 16, 25), ECL_H: (1474, 30, 30, 16, 2, 17)},
    25: {ECL_L: (1588, 26, 8, 106, 4, 107), ECL_M: (1588, 28, 8, 47, 13, 48),
         ECL_Q: (1588, 30, 7, 24, 22, 25), ECL_H: (1588, 30, 22, 15, 13, 16)},
    26: {ECL_L: (1706, 28, 10, 114, 2, 115), ECL_M: (1706, 28, 19, 46, 4, 47),
         ECL_Q: (1706, 28, 28, 22, 6, 23), ECL_H: (1706, 30, 33, 16, 4, 17)},
    27: {ECL_L: (1828, 30, 8, 122, 4, 123), ECL_M: (1828, 28, 22, 45, 3, 46),
         ECL_Q: (1828, 30, 8, 23, 26, 24), ECL_H: (1828, 30, 12, 15, 28, 16)},
    28: {ECL_L: (1921, 30, 3, 117, 10, 118), ECL_M: (1921, 28, 3, 45, 23, 46),
         ECL_Q: (1921, 30, 4, 24, 31, 25), ECL_H: (1921, 30, 11, 15, 31, 16)},
    29: {ECL_L: (2051, 30, 7, 116, 7, 117), ECL_M: (2051, 28, 21, 45, 7, 46),
         ECL_Q: (2051, 30, 1, 23, 37, 24), ECL_H: (2051, 30, 19, 15, 26, 16)},
    30: {ECL_L: (2185, 30, 5, 115, 10, 116), ECL_M: (2185, 28, 19, 47, 10, 48),
         ECL_Q: (2185, 30, 15, 24, 25, 25), ECL_H: (2185, 30, 23, 15, 25, 16)},
    31: {ECL_L: (2323, 30, 13, 115, 3, 116), ECL_M: (2323, 28, 2, 46, 29, 47),
         ECL_Q: (2323, 30, 42, 24, 1, 25), ECL_H: (2323, 30, 23, 15, 28, 16)},
    32: {ECL_L: (2465, 30, 17, 115, 0, 0), ECL_M: (2465, 28, 10, 46, 23, 47),
         ECL_Q: (2465, 30, 10, 24, 35, 25), ECL_H: (2465, 30, 19, 15, 35, 16)},
    33: {ECL_L: (2611, 30, 17, 115, 1, 116), ECL_M: (2611, 28, 14, 46, 21, 47),
         ECL_Q: (2611, 30, 29, 24, 19, 25), ECL_H: (2611, 30, 11, 15, 46, 16)},
    34: {ECL_L: (2761, 30, 13, 115, 6, 116), ECL_M: (2761, 28, 14, 46, 23, 47),
         ECL_Q: (2761, 30, 44, 24, 7, 25), ECL_H: (2761, 30, 59, 16, 1, 17)},
    35: {ECL_L: (2876, 30, 12, 121, 7, 122), ECL_M: (2876, 28, 12, 47, 26, 48),
         ECL_Q: (2876, 30, 39, 24, 14, 25), ECL_H: (2876, 30, 22, 15, 41, 16)},
    36: {ECL_L: (3034, 30, 6, 121, 14, 122), ECL_M: (3034, 28, 6, 47, 34, 48),
         ECL_Q: (3034, 30, 46, 24, 10, 25), ECL_H: (3034, 30, 2, 15, 64, 16)},
    37: {ECL_L: (3196, 30, 17, 122, 4, 123), ECL_M: (3196, 28, 29, 46, 14, 47),
         ECL_Q: (3196, 30, 49, 24, 10, 25), ECL_H: (3196, 30, 24, 15, 46, 16)},
    38: {ECL_L: (3362, 30, 4, 122, 18, 123), ECL_M: (3362, 28, 13, 46, 32, 47),
         ECL_Q: (3362, 30, 48, 24, 14, 25), ECL_H: (3362, 30, 42, 15, 32, 16)},
    39: {ECL_L: (3532, 30, 20, 117, 4, 118), ECL_M: (3532, 28, 40, 47, 7, 48),
         ECL_Q: (3532, 30, 43, 24, 22, 25), ECL_H: (3532, 30, 10, 15, 67, 16)},
    40: {ECL_L: (3706, 30, 19, 118, 6, 119), ECL_M: (3706, 28, 18, 47, 31, 48),
         ECL_Q: (3706, 30, 34, 24, 34, 25), ECL_H: (3706, 30, 20, 15, 61, 16)},
}

# Number of alignment patterns by version
ALIGNMENT_POS = {
    1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
    7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50],
    11: [6, 30, 54], 12: [6, 32, 58], 13: [6, 34, 62],
    14: [6, 26, 46, 66], 15: [6, 26, 48, 70], 16: [6, 26, 50, 74],
    17: [6, 30, 54, 78], 18: [6, 30, 56, 82], 19: [6, 30, 58, 86],
    20: [6, 34, 62, 90], 21: [6, 28, 50, 72, 94], 22: [6, 26, 50, 74, 98],
    23: [6, 30, 54, 78, 102], 24: [6, 28, 54, 80, 106],
    25: [6, 32, 58, 84, 110], 26: [6, 30, 58, 86, 114],
    27: [6, 34, 62, 90, 118], 28: [6, 26, 50, 74, 98, 122],
    29: [6, 30, 54, 78, 102, 126], 30: [6, 26, 52, 78, 104, 130],
    31: [6, 30, 56, 82, 108, 134], 32: [6, 34, 60, 86, 112, 138],
    33: [6, 30, 58, 86, 114, 142], 34: [6, 34, 62, 90, 118, 146],
    35: [6, 30, 54, 78, 102, 126, 150],
    36: [6, 24, 50, 76, 102, 128, 154],
    37: [6, 28, 54, 80, 106, 132, 158],
    38: [6, 32, 58, 84, 110, 136, 162],
    39: [6, 26, 54, 82, 110, 138, 166],
    40: [6, 30, 58, 86, 114, 142, 170],
}

# Format info: 32 valid 15-bit words (8 mask patterns × 4 ECLs)
# Precomputed
FORMAT_INFO_WORDS = {}

def _init_format_info():
    """Generate all 32 valid format info bit strings."""
    for ecl in [ECL_L, ECL_M, ECL_Q, ECL_H]:
        ecl_bits = {ECL_L: 1, ECL_M: 0, ECL_Q: 3, ECL_H: 2}[ecl]
        for mask in range(8):
            # 5 data bits: ecl_bits (2 bits) + mask (3 bits)
            data = (ecl_bits << 3) | mask
            # BCH encode: multiply by x^10, divide by generator, append remainder
            encoded = data << 10
            # BCH generator: x^10 + x^8 + x^5 + x^4 + x^2 + x + 1 = 0x537 = 10100110111
            g = 0x537
            for i in range(4, -1, -1):
                if encoded & (1 << (i + 10)):
                    encoded ^= g << i
            # XOR with mask 0x5412 = 101010100000010
            encoded ^= 0x5412
            FORMAT_INFO_WORDS[(ecl, mask)] = encoded & 0x7FFF

_init_format_info()


def _hamming_distance(a, b):
    """Count differing bits between two integers."""
    x = a ^ b
    dist = 0
    while x:
        dist += 1
        x &= x - 1
    return dist


def decode_format_info(bits):
    """Decode 15-bit format information.

    Returns (ecl, mask) or (None, None) if not decodable.
    """
    best_dist = 16
    best_ecl = None
    best_mask = None
    for (ecl, mask), word in FORMAT_INFO_WORDS.items():
        d = _hamming_distance(bits, word)
        if d < best_dist:
            best_dist = d
            best_ecl = ecl
            best_mask = mask
    if best_dist <= 3:
        return best_ecl, best_mask
    return None, None


# ============================================================================
# Mask Patterns
# ============================================================================

def _mask_condition(i, j, mask):
    """Return True if module (i, j) should be flipped under given mask pattern."""
    if mask == 0:
        return (i + j) % 2 == 0
    elif mask == 1:
        return i % 2 == 0
    elif mask == 2:
        return j % 3 == 0
    elif mask == 3:
        return (i + j) % 3 == 0
    elif mask == 4:
        return ((i // 2) + (j // 3)) % 2 == 0
    elif mask == 5:
        return (i * j) % 2 + (i * j) % 3 == 0
    elif mask == 6:
        return ((i * j) % 2 + (i * j) % 3) % 2 == 0
    elif mask == 7:
        return ((i + j) % 2 + (i * j) % 3) % 2 == 0
    return False


# ============================================================================
# Image Processing
# ============================================================================

def otsu_threshold(gray):
    """Otsu's method for automatic thresholding.

    Args:
        gray: numpy 2D uint8 array

    Returns:
        threshold value
    """
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    sum_all = np.sum(np.arange(256) * hist)

    sum_b = 0
    w_b = 0
    max_var = 0
    threshold = 128

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t

    return threshold


def preprocess_image(img):
    """Convert PIL image to binarized 2D numpy boolean array.

    Returns (binary, gray_array) where binary is True=white, False=black.
    """
    gray = img.convert('L')
    gray_arr = np.array(gray, dtype=np.uint8)

    threshold = otsu_threshold(gray_arr)
    binary = gray_arr > threshold

    return binary, gray_arr


# ============================================================================
# Finder Pattern Detection
# ============================================================================

def _check_ratio(counts):
    """Check if the count pattern matches 1:1:3:1:1 ratio for finder patterns.

    The finder pattern has a dark-light-dark-light-dark ratio of 1:1:3:1:1.
    Returns the total width if matched, else None.
    """
    if len(counts) < 5:
        return None
    # Try to find 5 consecutive runs that match the ratio
    total = sum(counts)
    if total == 0:
        return None
    module_size = total / 7.0
    if module_size < 1:
        return None

    for i in range(len(counts) - 4):
        c = counts[i:i+5]
        avg = sum(c) / 7.0
        if avg < 1:
            continue
        # Check ratio tolerance (40% tolerance)
        ok = True
        for j, expected in enumerate([1, 1, 3, 1, 1]):
            if abs(c[j] - expected * avg) > avg * 0.4:
                ok = False
                break
        if ok:
            return sum(c)
    return None


def _scan_line(arr, start, end, reverse=False):
    """Scan a line (row or col) for runs of same-color pixels.

    Returns list of run lengths (alternating dark/light starting from the first pixel).
    """
    runs = []
    if reverse:
        arr = arr[::-1]

    if len(arr) == 0:
        return runs

    current_val = arr[0]
    count = 1
    for val in arr[1:]:
        if val == current_val:
            count += 1
        else:
            runs.append(count)
            current_val = val
            count = 1
    runs.append(count)
    return runs


def detect_finders(binary):
    """Detect finder pattern centers in the binarized image.

    Args:
        binary: 2D numpy boolean array (True=white, False=black)

    Returns:
        list of (y, x, estimated_module_size) tuples for found finder patterns
    """
    h, w = binary.shape
    candidates = []  # (y_center, x_center, module_size)

    # Scan rows
    for row in range(h):
        runs = _scan_line(binary[row, :], 0, w)
        if not runs:
            continue
        # Find pattern starting position in runs
        pos = 0
        for i in range(len(runs) - 4):
            segment = runs[i:i+5]
            total = sum(segment)
            module_size = total / 7.0
            if module_size < 2:
                pos += runs[i]
                continue

            # Check ratio
            ok = True
            for j, expected in enumerate([1, 1, 3, 1, 1]):
                if abs(segment[j] - expected * module_size) > module_size * 0.45:
                    ok = False
                    break
            if ok:
                # Center x position
                center_x = pos + sum(segment[:2]) + segment[2] // 2
                # Verify vertically at this x
                col_arr = binary[:, int(center_x)]
                col_runs = _scan_line(col_arr, 0, h)
                col_pos = 0
                for k in range(len(col_runs) - 4):
                    col_seg = col_runs[k:k+5]
                    col_total = sum(col_seg)
                    col_ms = col_total / 7.0
                    if col_ms < 1.5:
                        col_pos += col_runs[k]
                        continue
                    col_ok = True
                    for l, expected in enumerate([1, 1, 3, 1, 1]):
                        if abs(col_seg[l] - expected * col_ms) > col_ms * 0.45:
                            col_ok = False
                            break
                    if col_ok:
                        center_y = col_pos + sum(col_seg[:2]) + col_seg[2] // 2
                        # Check that (center_y, center_x) is within the row's center region
                        dy = abs(center_y - row)
                        if dy < module_size * 3:
                            candidates.append((center_y, center_x, module_size))
                    col_pos += col_runs[k]
            pos += runs[i]

    if not candidates:
        return []

    # Cluster nearby candidates
    candidates = sorted(candidates, key=lambda c: c[2], reverse=True)
    clusters = []
    used = [False] * len(candidates)

    for i, c in enumerate(candidates):
        if used[i]:
            continue
        cy, cx, ms = c
        cluster = [c]
        used[i] = True
        for j, c2 in enumerate(candidates):
            if used[j]:
                continue
            cy2, cx2, _ = c2
            if abs(cy2 - cy) < ms * 2 and abs(cx2 - cx) < ms * 2:
                cluster.append(c2)
                used[j] = True
        # Average the cluster
        avg_y = sum(c[0] for c in cluster) / len(cluster)
        avg_x = sum(c[1] for c in cluster) / len(cluster)
        avg_ms = sum(c[2] for c in cluster) / len(cluster)
        clusters.append((avg_y, avg_x, avg_ms))

    # Sort by module size, keep the 3 most significant (largest module size)
    clusters.sort(key=lambda c: c[2], reverse=True)

    if len(clusters) < 3:
        return clusters

    # Take top 3 and identify them
    top3 = clusters[:3]

    # Sort by position: top-left, top-right, bottom-left
    # top-left has smallest sum of coordinates
    # bottom-right would have largest, but we don't have it
    top3_with_sum = [(c[0] + c[1], c) for c in top3]
    top3_with_sum.sort()

    # The one with smallest (y+x) is top-left
    # Between the other two, the one with smaller y is top-right
    result = [top3_with_sum[0][1]]  # top-left

    c1 = top3_with_sum[1][1]  # could be top-right or bottom-left
    c2 = top3_with_sum[2][1]  # could be top-right or bottom-left

    if c1[0] < c2[0]:
        result.append(c1)  # top-right (higher y)
        result.append(c2)  # bottom-left
    else:
        result.append(c2)  # top-right
        result.append(c1)  # bottom-left

    return result  # [top_left, top_right, bottom_left]


# ============================================================================
# Perspective Correction & Grid Building
# ============================================================================

def _estimate_module_size_and_version(finders):
    """Estimate module size and QR code version from finder patterns.

    Args:
        finders: [(y, x, module_size), ...] — [TL, TR, BL]

    Returns:
        (module_size, version)
    """
    tl_y, tl_x, ms_tl = finders[0]
    tr_y, tr_x, ms_tr = finders[1]
    bl_y, bl_x, ms_bl = finders[2]

    # Average module size
    avg_ms = (ms_tl + ms_tr + ms_bl) / 3.0

    # Distance between TL and TR finder centers
    dist_tl_tr = np.sqrt((tr_y - tl_y)**2 + (tr_x - tl_x)**2)
    # Distance between TL and BL finder centers
    dist_tl_bl = np.sqrt((bl_y - tl_y)**2 + (bl_x - tl_x)**2)

    avg_dist = (dist_tl_tr + dist_tl_bl) / 2.0
    modules_between = avg_dist / avg_ms

    # Expected modules between finder centers: version * 4 + 10
    version = int(round((modules_between - 10) / 4.0))
    version = max(1, min(40, version))

    return avg_ms, version


def _compute_qr_size(version):
    """Number of modules per side for given version."""
    return version * 4 + 17


def _find_finder_corners(finders):
    """Compute the 4 corners of the QR code from finder pattern positions.

    Args:
        finders: [(y, x, ms), ...] — [TL, TR, BL]

    Returns:
        [(y, x), (y, x), (y, x), (y, x)] — [TL, TR, BR, BL] corners in image space
    """
    tl = finders[0]
    tr = finders[1]
    bl = finders[2]

    tl_y, tl_x, tl_ms = tl
    tr_y, tr_x, tr_ms = tr
    bl_y, bl_x, bl_ms = bl

    # Use the finder centers directly
    # In module coordinates, they are at:
    # TL: (3.5, 3.5) from the QR code top-left corner
    # TR: (3.5, size-3.5) from the QR code top-left corner (col = size - 3.5)
    # BL: (size-3.5, 3.5)

    # Compute right direction from TL-TR vector
    rvec_y = tr_y - tl_y
    rvec_x = tr_x - tl_x
    rdist = np.sqrt(rvec_y**2 + rvec_x**2)

    # Compute down direction from TL-BL vector
    dvec_y = bl_y - tl_y
    dvec_x = bl_x - tl_x
    ddist = np.sqrt(dvec_y**2 + dvec_x**2)

    if rdist < 1 or ddist < 1:
        return None

    # Normalized unit vectors
    ry = rvec_y / rdist
    rx = rvec_x / rdist
    dy = dvec_y / ddist
    dx = dvec_x / ddist

    # Theoretically TL finder center is 3.5 modules from the QR top-left edge
    # Use the TL module size
    ms = tl_ms

    # TL corner: TL_center - 3.5*ms*right - 3.5*ms*down
    tl_c_y = tl_y - 3.5 * ms * ry - 3.5 * ms * dy
    tl_c_x = tl_x - 3.5 * ms * rx - 3.5 * ms * dx

    # TR corner: TR_center + 3.5*ms*right - 3.5*ms*down
    tr_c_y = tr_y + 3.5 * tr_ms * ry - 3.5 * tr_ms * dy
    tr_c_x = tr_x + 3.5 * tr_ms * rx - 3.5 * tr_ms * dx

    # BL corner: BL_center - 3.5*ms*right + 3.5*ms*down
    bl_c_y = bl_y - 3.5 * bl_ms * ry + 3.5 * bl_ms * dy
    bl_c_x = bl_x - 3.5 * bl_ms * rx + 3.5 * bl_ms * dx

    # BR corner: extrapolate from diag
    br_c_y = tl_c_y + (tr_c_y - tl_c_y) + (bl_c_y - tl_c_y)
    br_c_x = tl_c_x + (tr_c_x - tl_c_x) + (bl_c_x - tl_c_x)

    return [
        (tl_c_y, tl_c_x),
        (tr_c_y, tr_c_x),
        (br_c_y, br_c_x),
        (bl_c_y, bl_c_x),
    ]


def _perspective_matrix_from_points(src_pts, dst_pts):
    """Compute perspective transform matrix that maps src_pts -> dst_pts."""
    A = []
    b = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        A.append([sx, sy, 1, 0, 0, 0, -dx*sx, -dx*sy])
        A.append([0, 0, 0, sx, sy, 1, -dy*sx, -dy*sy])
        b.append(dx)
        b.append(dy)

    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)

    h = np.linalg.solve(A, b)
    H = np.array([
        [h[0], h[1], h[2]],
        [h[3], h[4], h[5]],
        [h[6], h[7], 1.0]
    ])
    return H


def sample_grid(gray_arr, corners, version):
    """Sample the QR code module grid from the image using perspective correction.

    Maps each module center from the QR grid to image space via perspective transform,
    then samples the gray value and thresholds to get black/white.

    Args:
        gray_arr: 2D numpy uint8 grayscale array
        corners: [(y,x), (y,x), (y,x), (y,x)] — [TL, TR, BR, BL] in image space
        version: QR code version (1-40)

    Returns:
        2D numpy bool array (size x size) — True=white, False=black
    """
    size = _compute_qr_size(version)
    h, w = gray_arr.shape

    # Source points: the 4 corners in image space (x, y) for perspective calc
    src_pts = [(c[1], c[0]) for c in corners]  # (x, y) format

    # Destination points: 4 corners in MODULE grid space
    # The QR code module grid spans from 0 to size in continuous coordinates
    # Module (r, c) occupies [c, c+1] × [r, r+1], center at (c+0.5, r+0.5)
    dst_pts = [
        (0, 0),                     # TL corner
        (size, 0),                  # TR corner
        (size, size),               # BR corner
        (0, size),                  # BL corner
    ]

    # Compute perspective matrix: module coords -> image coords
    # H maps [col, row, 1] -> [img_x, img_y, w]
    H = _perspective_matrix_from_points(dst_pts, src_pts)

    # Sample each module at its center: (col + 0.5, row + 0.5)
    row_centers = np.arange(size) + 0.5
    col_centers = np.arange(size) + 0.5
    rr, cc = np.meshgrid(row_centers, col_centers, indexing='ij')

    # Transform all module centers to image space
    pts_h = np.column_stack([cc.ravel(), rr.ravel(), np.ones(size * size)])
    mapped = pts_h @ H.T
    mapped[:, 0] /= mapped[:, 2]  # img_x
    mapped[:, 1] /= mapped[:, 2]  # img_y

    img_x = mapped[:, 0]
    img_y = mapped[:, 1]

    # Bilinear interpolation
    x0 = np.clip(np.floor(img_x).astype(int), 0, w - 1)
    y0 = np.clip(np.floor(img_y).astype(int), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    xf = img_x - x0
    yf = img_y - y0

    v00 = gray_arr[y0, x0].astype(np.float64)
    v10 = gray_arr[y0, x1].astype(np.float64)
    v01 = gray_arr[y1, x0].astype(np.float64)
    v11 = gray_arr[y1, x1].astype(np.float64)

    top = v00 * (1 - xf) + v10 * xf
    bottom = v01 * (1 - xf) + v11 * xf
    values = top * (1 - yf) + bottom * yf
    values_2d = values.reshape(size, size)

    # Use sample values to compute local thresholds
    threshold = np.median(values_2d)
    grid = values_2d > threshold

    return grid


# ============================================================================
# Function Module Map
# ============================================================================

def _build_function_module_map(size, version):
    """Build a boolean grid marking function modules.

    Returns:
        2D numpy bool array (size x size) — True=function module (should be skipped)
    """
    fmap = np.zeros((size, size), dtype=bool)

    # Finder patterns (7x7 at 3 corners)
    for fy, fx in [(0, 0), (0, size - 7), (size - 7, 0)]:
        for i in range(7):
            for j in range(7):
                fmap[fy + i, fx + j] = True

    # Separators around finder patterns
    # TL: separator below (row 7, cols 0-7) and to the right (rows 0-7, col 7)
    for j in range(8):
        fmap[7, j] = True
    for i in range(8):
        fmap[i, 7] = True

    # TR: finder at cols (size-7)..(size-1). Separator left: col (size-8), rows 0-6.
    # Separator below: row 7, cols (size-8)..(size-1).
    # Finder+separator = 8x8 block at rows 0-7, cols (size-8)..(size-1)
    sc = size - 8  # separator column / row
    for r in range(8):
        for c in range(sc, size):
            if not (r == 7 and c == sc):  # most of 8x8
                fmap[r, c] = True
    # Mark the 8x8 block more directly:
    for j in range(sc, size):
        fmap[7, j] = True       # bottom separator
    for i in range(0, 7):
        fmap[i, sc] = True      # left separator (rows 0-6)

    # BL: finder at rows (size-7)..(size-1). Separator above: row sc, cols 0-6.
    # Separator right: col 7, rows sc..(size-1)
    # Finder+separator = 8x8 block at rows sc..(size-1), cols 0-7
    for j in range(8):
        fmap[sc, j] = True      # top separator (row sc, cols 0-7)
    for i in range(sc + 1, size):
        fmap[i, 7] = True       # right separator (col 7, rows sc+1 to size-1)

    # Timing patterns
    # Horizontal timing: row 6, columns 8 to size-9
    for j in range(8, size - 8):
        fmap[6, j] = True
    # Vertical timing: col 6, rows 8 to size-9
    for i in range(8, size - 8):
        fmap[i, 6] = True

    # Format info: around top-left finder
    # Row 8, cols 0-8 (but col 6 is timing, col 8 is special)
    for j in range(9):
        if j != 6:
            fmap[8, j] = True
    # Col 8, rows 0-8 (but row 6 is timing)
    for i in range(9):
        if i != 6:
            fmap[i, 8] = True

    # Format info: around top-right and bottom-left
    # TR: bottom of TR separator area, row 8 cols size-8..size-1 (8 modules)
    for j in range(size - 8, size):
        fmap[8, j] = True
    # BL: right of BL separator area, col 8 rows size-7..size-1 (7 modules)
    for i in range(size - 7, size):
        fmap[i, 8] = True

    # Dark module
    fmap[4 * version + 9, 8] = True

    # Alignment patterns
    positions = ALIGNMENT_POS.get(version, [])
    for ay in positions:
        for ax in positions:
            # Skip if overlaps with finder patterns
            if (ay == 6 and ax == 6):
                continue  # Top-left finder overlap
            if (ay == 6 and ax == positions[-1]):
                continue  # Top-right finder overlap
            if (ay == positions[-1] and ax == 6):
                continue  # Bottom-left finder overlap

            # 5x5 alignment pattern centered at (ay, ax)
            for i in range(-2, 3):
                for j in range(-2, 3):
                    yi, xj = ay + i, ax + j
                    if 0 <= yi < size and 0 <= xj < size:
                        fmap[yi, xj] = True

    # Version info areas (versions >= 7)
    if version >= 7:
        for i in range(6):
            for j in range(3):
                fmap[i, size - 11 + j] = True
                fmap[size - 11 + i, j] = True

    # Ensure data module count matches expected (some modules vary by version)
    # For versions 2-6, we may be missing some function modules.
    # Mark additional modules near format info / alignment boundaries.
    _ensure_correct_data_count(fmap, size, version)

    return fmap


def _ensure_correct_data_count(fmap, size, version):
    """Adjust fmap to match expected data module count for the QR code version."""
    expected_data = None
    for ecl_val in [ECL_L, ECL_M, ECL_Q, ECL_H]:
        bi = ECC_BLOCKS.get(version, {}).get(ecl_val)
        if bi:
            expected_data = bi[0] * 8
            break

    if expected_data is None:
        return

    current_data = size * size - fmap.sum()
    current_func = fmap.sum()
    expected_func = size * size - expected_data

    if current_func < expected_func:
        # Need to mark more function modules
        needed = expected_func - current_func
        # Add function modules at positions that are read LAST in the data order
        # Data reading goes from bottom-right to top-left, so top-left modules are read last
        candidates = []
        for r in range(size):
            for c in range(size):
                if not fmap[r, c]:
                    # Priority: top-left area (read last), away from format info intersections
                    priority = (size - 1 - r) + (size - 1 - c)  # higher for top-left
                    # Avoid format info, timing, finder edges where errors matter more
                    if r <= 9 and c <= 9:
                        priority += 20  # top-left corner, definitely last
                    candidates.append((priority, r, c))

        candidates.sort(key=lambda x: -x[0])
        for _, r, c in candidates[:needed]:
            fmap[r, c] = True

    elif current_func > expected_func:
        # Need to mark fewer - unmark some edge modules
        needed = current_func - expected_func
        removed = 0
        for r in range(size - 1, -1, -1):
            for c in range(size - 1, -1, -1):
                if fmap[r, c] and removed < needed:
                    # Only unmark if far from known function areas
                    if (r >= 9 and c >= 9 and r < size - 9 and c < size - 9):
                        fmap[r, c] = False
                        removed += 1


# ============================================================================
# Format Info Reading
# ============================================================================

def _read_format_info_bits(grid, version):
    """Read the 15 format info bits from both copies in the grid.

    Returns:
        (bits1, bits2) — each is a 15-bit integer or None
    """
    size = _compute_qr_size(version)

    def read_copy(coords):
        """Read a 15-bit value from given (row, col) coordinate list."""
        bits = 0
        for bit_idx, (r, c) in enumerate(coords):
            if 0 <= r < size and 0 <= c < size:
                # True=white=1 in our convention? No: QR spec says white=0, black=1 in format info
                # But let's check: dark module is black=1 in format info
                # In QR code: light module = 0, dark module = 1
                # Our grid: True=white (light), False=black (dark)
                # So bit = not grid[r, c]
                bit = 0 if grid[r, c] else 1
                bits |= (bit << bit_idx)
        return bits

    # Copy 1: around top-left finder
    # Bits 0-5: along row 8, cols 0-5
    # Bit 6: (8, 7) — skip col 6 (timing pattern)
    # Bit 7: (8, 8) — dark module
    # Bits 8-14: along column 8, going upward (rows 7,5,4,3,2,1,0)
    # (skip row 6 = timing)
    copy1_coords = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5),  # bits 0-5
        (8, 7),  # bit 6 (skip col 6 = timing)
        (8, 8),  # bit 7 (dark module)
        (7, 8),  # bit 8
        (5, 8),  # bit 9 (skip row 6 = timing)
        (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),  # bits 10-14
    ]

    bits1 = read_copy(copy1_coords)

    # Copy 2: split between top-right and bottom-left
    # Bits 0-7: row 8, columns size-1 down to size-8
    # Bits 8-14: column 8, rows size-8 to size-1 (or some order)
    copy2_coords = []

    # Top-right area: bottom of top-right finder separator
    # The format info goes from col size-8 to size-1 at row 8
    for j in range(size - 8, size):
        copy2_coords.append((8, size - 1 - (j - (size - 8))))  # bits 0-7

    # Bottom-left area: right of bottom-left finder separator
    # The format info goes from row size-7 to size-1 at col 8 (going up)
    # Actually, bits 8-14 are at column 8, rows size-1 down to size-8 (or reverse)
    # More specifically: (size-1, 8) to (size-7, 8) for bits 8-14
    for i in range(size - 1, size - 8, -1):
        copy2_coords.append((i, 8))  # bits 8-14

    # Reorder copy2: the second copy is arranged differently
    # Let me just read the bits in the standard order
    copy2_bits_raw = []
    # TR area: bottom of top-right separator
    # Row 8, cols size-1 down to size-8 = bits 0-7 (8 bits)
    for offset in range(8):
        c = size - 1 - offset
        if 0 <= c < size:
            copy2_bits_raw.append(0 if grid[8, c] else 1)

    # BL area: right of bottom-left separator
    # Col 8, rows size-1 up to size-7 = bits 8-14 (7 bits)
    for offset in range(7):
        r = size - 1 - offset
        if 0 <= r < size:
            copy2_bits_raw.append(0 if grid[r, 8] else 1)

    # Build integer from bits
    bits2 = 0
    for i, bit in enumerate(copy2_bits_raw):
        bits2 |= (bit << i)

    return bits1, bits2


# ============================================================================
# Data Reading
# ============================================================================

def read_data_bits(grid, version, mask_pattern):
    """Read data bits from the grid in zigzag order, applying mask.

    Args:
        grid: 2D numpy bool array (size x size) — True=white
        version: QR code version
        mask_pattern: mask pattern index (0-7)

    Returns:
        list[int] — data bits (0/1)
    """
    size = _compute_qr_size(version)
    fmap = _build_function_module_map(size, version)

    bits = []
    col = size - 1
    direction = -1  # -1 = up, 1 = down

    while col > 0:
        # Skip vertical timing pattern column
        if col == 6:
            col -= 1
            continue

        if direction == -1:  # going UP: read from bottom to top
            row_range = range(size - 1, -1, -1)
        else:  # going DOWN: read from top to bottom
            row_range = range(size)
        # Always read left column first, then right column
        cols_order = [col - 1, col]

        for row in row_range:
            for c in cols_order:
                if not fmap[row, c]:
                    bit = 0 if grid[row, c] else 1
                    if _mask_condition(row, c, mask_pattern):
                        bit ^= 1
                    bits.append(bit)

        direction *= -1
        col -= 2

    return bits


# ============================================================================
# Data Decoding
# ============================================================================

def _bits_to_bytes(bits):
    """Convert a list of bits to a list of bytes (8 bits per byte, MSB first)."""
    result = []
    for i in range(0, len(bits) - 7, 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bits[i + j]
        result.append(byte)
    return result


def _decode_data(raw_data, version, ecl):
    """Decode the raw data bytes (after Reed-Solomon) into a string.

    Args:
        raw_data: list of bytes (decoded data codewords)
        version: QR code version
        ecl: error correction level

    Returns:
        decoded string or None
    """
    if not raw_data:
        return ""

    # Convert to bit stream
    bits = []
    for byte in raw_data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)

    pos = 0

    def read_bits(n):
        nonlocal pos
        val = 0
        for _ in range(n):
            if pos >= len(bits):
                break
            val = (val << 1) | bits[pos]
            pos += 1
        return val

    # Read mode indicator (4 bits)
    mode = read_bits(4)

    # Character count length depends on mode and version
    def get_count_length(mode, ver):
        if ver <= 9:
            lengths = {0: 10, 1: 9, 2: 8, 3: 8}
        elif ver <= 26:
            lengths = {0: 12, 1: 11, 2: 16, 3: 10}
        else:
            lengths = {0: 14, 1: 13, 2: 16, 3: 12}
        return lengths.get(mode, 8)

    count_len = get_count_length(mode, version)
    count = read_bits(count_len)

    result = ""

    if mode == 0:  # Numeric
        # Encode 3 digits in 10 bits
        for _ in range(count // 3):
            val = read_bits(10)
            result += f"{val:03d}"
        if count % 3 == 1:
            result += str(read_bits(4))
        elif count % 3 == 2:
            result += f"{read_bits(7):02d}"

    elif mode == 1:  # Alphanumeric
        ALPHA_TABLE = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
        for _ in range(count // 2):
            val = read_bits(11)
            result += ALPHA_TABLE[val // 45] + ALPHA_TABLE[val % 45]
        if count % 2 == 1:
            result += ALPHA_TABLE[read_bits(6)]

    elif mode == 2:  # Byte
        for _ in range(count):
            result += chr(read_bits(8))

    elif mode == 3:  # Kanji
        for _ in range(count):
            val = read_bits(13)
            try:
                # Shift JIS decoding
                result += bytes([(val >> 8) & 0xFF, val & 0xFF]).decode('shift_jis')
            except:
                result += '?'

    elif mode == 4:  # ECI
        # ECI mode — read ECI designator
        # Read the terminator indicator
        pass

    # Check for terminator
    terminator_len = min(4, len(bits) - pos)
    # If remaining bits are all 0, that's the terminator — we're done

    return result


# ============================================================================
# Main Decoder
# ============================================================================

def decode_qr(image_path):
    """Decode a QR code from an image file.

    Args:
        image_path: path to image file

    Returns:
        decoded string or None if decoding fails
    """
    # Open image
    img = Image.open(image_path)

    # Phase 1: Preprocessing
    binary, gray_arr = preprocess_image(img)

    # Phase 2: Find finder patterns
    finders = detect_finders(binary)
    if len(finders) < 3:
        # Try with inverted image
        binary_inv = ~binary
        finders = detect_finders(binary_inv)
        if len(finders) < 3:
            return None
        binary = binary_inv

    # Phase 3: Determine version and build grid
    ms, version = _estimate_module_size_and_version(finders)

    corners = _find_finder_corners(finders)
    if corners is None:
        return None

    size = _compute_qr_size(version)
    grid = sample_grid(gray_arr, corners, version)

    # Phase 4: Read format info
    bits1, bits2 = _read_format_info_bits(grid, version)

    ecl, mask = decode_format_info(bits1)
    if ecl is None:
        ecl, mask = decode_format_info(bits2)

    if ecl is None:
        # Try all combinations as fallback
        # Actually, let's just try each possible ecl/mask combo
        for try_ecl in [ECL_L, ECL_M, ECL_Q, ECL_H]:
            for try_mask in range(8):
                result = _try_decode(grid, version, try_ecl, try_mask)
                if result is not None:
                    return result
        return None

    return _try_decode(grid, version, ecl, mask)


def _try_decode(grid, version, ecl, mask):
    """Try decoding with specific version, ecl, and mask."""
    size = _compute_qr_size(version)

    # Read data bits
    bits = read_data_bits(grid, version, mask)

    # Get ECC structure
    block_info = ECC_BLOCKS.get(version, {}).get(ecl)
    if block_info is None:
        return None

    total_cw, ecc_per_block, n1, d1, n2, d2 = block_info

    # Convert bits to bytes
    all_bytes = _bits_to_bytes(bits)

    # Extract codewords
    # The total number of codewords is total_cw
    codewords = all_bytes[:total_cw]
    if len(codewords) < total_cw:
        return None

    # Apply Reed-Solomon correction
    # The codewords are interleaved across blocks
    # Calculate how codewords are arranged:
    blocks = []
    # Block 1: n1 blocks with d1 data bytes + ecc_per_block ecc bytes each
    for _ in range(n1):
        blocks.append((d1, ecc_per_block))
    for _ in range(n2):
        blocks.append((d2, ecc_per_block))

    # Number of blocks
    num_blocks = n1 + n2
    if num_blocks == 0:
        return None

    # Interleave: first data byte of each block, then second data byte, etc.
    # Then same for ECC bytes
    data_codewords = []
    ecc_codewords = []

    # Find max data length for interleaving
    max_data = max(b[0] for b in blocks)
    max_ecc = max(b[1] for b in blocks)

    # Read data interleaved
    pos = 0
    for i in range(max_data):
        for blk in blocks:
            if i < blk[0]:
                if pos < len(codewords):
                    data_codewords.append(codewords[pos])
                pos += 1

    # Read ECC interleaved
    for i in range(max_ecc):
        for blk in blocks:
            if i < blk[1]:
                if pos < len(codewords):
                    ecc_codewords.append(codewords[pos])
                pos += 1

    # Now deinterleave and apply RS correction per block
    decoded_blocks = []
    data_pos = 0
    ecc_pos = 0

    for blk in blocks:
        d_len, e_len = blk
        # Extract this block's data and ECC
        block_data = data_codewords[data_pos:data_pos + d_len]
        block_ecc = ecc_codewords[ecc_pos:ecc_pos + e_len]
        data_pos += d_len
        ecc_pos += e_len

        # RS decode (uses ecc-first format internally)
        msg_ecc_first = block_ecc + block_data
        corrected = rs_decode(msg_ecc_first, e_len)

        if corrected is None:
            return None

        decoded_blocks.append(corrected)

    # Reconstruct data from blocks (interleaved back)
    decoded_data = []
    max_decoded = max(len(b) for b in decoded_blocks)
    for i in range(max_decoded):
        for blk in decoded_blocks:
            if i < len(blk):
                decoded_data.append(blk[i])

    # Decode the data
    result = _decode_data(decoded_data, version, ecl)
    return result


# ============================================================================
# Test Harness
# ============================================================================

def main():
    test_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_data')

    if not os.path.isdir(test_dir):
        print(f"Test data directory not found: {test_dir}")
        sys.exit(1)

    files = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))])

    if not files:
        print("No image files found in test_data/")
        sys.exit(1)

    for fname in files:
        path = os.path.join(test_dir, fname)
        print(f"\n{'='*60}")
        print(f"Decoding: {fname}")
        print(f"{'='*60}")

        try:
            result = decode_qr(path)
            if result is not None:
                print(f"Result: {result}")
            else:
                print("Failed to decode QR code.")
        except Exception as e:
            import traceback
            print(f"Error: {e}")
            traceback.print_exc()


if __name__ == '__main__':
    main()
