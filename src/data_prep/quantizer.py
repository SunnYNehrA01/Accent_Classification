import torch
import math

def quantize_scheme1_1bit(x):
    """
    Scheme 1: 1-bit Sign Quantization.
    Threshold at 0; output in {+1.0, -1.0}
    """
    q = torch.sign(x)
    q[q == 0] = 1.0 # Ensure exact zeros are mapped to +1.0
    return q

def quantize_scheme2_uniform(x, bit_depth):
    """
    Scheme 2: Uniform Mid-Tread Quantization.
    Linear PCM with step size Delta = 2^(1-B).
    """
    if bit_depth == 1: return quantize_scheme1_1bit(x)
    
    delta = 2 ** (1 - bit_depth)
    q = delta * torch.round(x / delta)
    
    clip_min = -1.0 + (delta / 2.0)
    clip_max = 1.0 - (delta / 2.0)
    
    return torch.clamp(q, min=clip_min, max=clip_max)

def quantize_scheme3_mulaw(x, bit_depth, mu=255.0):
    """
    Scheme 3: mu-Law Companding + Uniform Quantization.
    ITU-T G.711 standard.
    """
    if bit_depth == 1: return quantize_scheme1_1bit(x)
    
    # 1. Compress
    compressed = torch.sign(x) * (torch.log1p(mu * torch.abs(x)) / math.log1p(mu))
    
    # 2. Uniform Quantize
    quantized = quantize_scheme2_uniform(compressed, bit_depth)
    
    # 3. Expand (Inverse mu-law back to linear domain)
    expanded = torch.sign(quantized) * (torch.expm1(torch.abs(quantized) * math.log1p(mu)) / mu)
    return expanded

def quantize_scheme4_alaw(x, bit_depth, A=87.6):
    """
    Scheme 4: A-Law Companding + Uniform Quantization.
    ITU-T G.711 European standard.
    """
    if bit_depth == 1: return quantize_scheme1_1bit(x)
    
    abs_x = torch.abs(x)
    
    # 1. Compress
    mask = abs_x <= (1.0 / A)
    comp_small = (A * abs_x) / (1.0 + math.log(A))
    comp_large = (1.0 + torch.log(A * abs_x + 1e-8)) / (1.0 + math.log(A))
    compressed = torch.sign(x) * torch.where(mask, comp_small, comp_large)
    
    # 2. Uniform Quantize
    quantized = quantize_scheme2_uniform(compressed, bit_depth)
    
    # 3. Expand (Inverse A-law back to linear domain)
    abs_y = torch.abs(quantized)
    inv_threshold = 1.0 / (1.0 + math.log(A))
    mask_inv = abs_y <= inv_threshold
    
    exp_small = (abs_y * (1.0 + math.log(A))) / A
    exp_large = torch.exp((abs_y * (1.0 + math.log(A))) - 1.0) / A
    expanded = torch.sign(quantized) * torch.where(mask_inv, exp_small, exp_large)
    
    return expanded

def quantize_scheme5_log2(x, bit_depth):
    """
    Scheme 5: Logarithmic (Base-2) Quantization.
    Diagnostic non-linear reference (places fine resolution at the edges, coarse at zero).
    """
    if bit_depth == 1: return quantize_scheme1_1bit(x)
    
    # 1. Compress (Exponentially pushes values away from zero)
    compressed = torch.sign(x) * (torch.pow(2.0, torch.abs(x)) - 1.0)
    
    # 2. Uniform Quantize
    quantized = quantize_scheme2_uniform(compressed, bit_depth)
    
    # 3. Expand (Log2 pulls values back, simulating coarse center resolution)
    expanded = torch.sign(quantized) * torch.log2(1.0 + torch.abs(quantized))
    
    return expanded

def quantize_scheme6_clean(x):
    """
    Scheme 6: 16-bit Full Precision (Reference).
    Returns the tensor completely unmodified.
    """
    return x

# ==========================================
# MASTER ROUTER FUNCTION
# ==========================================
def apply_quantization(waveform, scheme, bit_depth):
    """
    Master function to route an audio tensor through the requested quantization scheme.
    
    Args:
        waveform (torch.Tensor): The clean 16-bit audio tensor bounded between [-1.0, 1.0].
        scheme (int): The scheme number (1 through 6).
        bit_depth (int): The target bit-depth (1, 2, 4, 8, 16).
        
    Returns:
        torch.Tensor: The quantized audio tensor.
    """
    # Enforce safe bounds just in case of weird audio spikes
    waveform = torch.clamp(waveform, min=-1.0, max=1.0)
    
    if scheme == 1:
        return quantize_scheme1_1bit(waveform)
    elif scheme == 2:
        return quantize_scheme2_uniform(waveform, bit_depth)
    elif scheme == 3:
        return quantize_scheme3_mulaw(waveform, bit_depth)
    elif scheme == 4:
        return quantize_scheme4_alaw(waveform, bit_depth)
    elif scheme == 5:
        return quantize_scheme5_log2(waveform, bit_depth)
    elif scheme == 6:
        return quantize_scheme6_clean(waveform)
    else:
        raise ValueError(f"Unknown Scheme: {scheme}. Must be between 1 and 6.")