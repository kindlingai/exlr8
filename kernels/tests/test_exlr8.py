import hashlib

import pytest
import torch

from . import reference as ref
from .conftest import load_kernel

exlr8 = load_kernel()

# FORMAT.md "Test values": the first 16 hex digits of the sha256 of one decoded tile (256 fp32, row-major (input,
# output), little-endian) with byte j = (37 j + 11) mod 256.
SPEC_TILES = {
    ("mcg", 1): "0f55b1ebabddf3dc", ("mcg", 2): "8dde4d941e508fa7", ("mcg", 3): "640c2065964c409d",
    ("mcg", 4): "43b9bff37b64f579", ("mcg", 5): "cc48fcc66caf3a41",
    ("mul1", 1): "24848da1282fbd70", ("mul1", 2): "5828c7200d079dad", ("mul1", 3): "eaa28e21af3b58e2",
    ("mul1", 4): "e24c0798dc46e799", ("mul1", 5): "3d1043cb44bdf76d",
    ("pmcgx", 0.5): "dd6bc537b173f3e8", ("pmcgx", 1): "f0c40ae8fe7f23d1", ("pmcgx", 1.5): "36a1897a31ccd5d4",
    ("pmcgx", 2): "d5b6cc4ed594469f", ("pmcgx", 2.5): "1428ff10cbc4044b", ("pmcgx", 3): "d4005af0b8591dc1",
    ("pmcgx", 3.5): "b9898c3e54ae2d7e", ("pmcgx", 4): "e407108ab19f224c", ("pmcgx", 4.5): "143277248d13e27c",
    ("pmcgx", 5): "c037dde67a1f5de4",
    ("mcg-f16", 6): "626bfe33614027e1", ("mul1-f16", 6): "8194763e86479b2e",
    ("pmcgx-f16", 5.5): "8d06db3bf149c785", ("pmcgx-f16", 6): "b888e32d22699015",
    ("pmul1x", 0.5): "2d5246bb48deff89", ("pmul1x", 1): "8025036245972646", ("pmul1x", 1.5): "37f9be48867ea152",
    ("pmul1x", 2): "98da956a07adbc79", ("pmul1x", 2.5): "f4946c25b34b2fe0", ("pmul1x", 3): "7a72d1dd5f2c8478",
    ("pmul1x", 3.5): "90a0efed5e77528e", ("pmul1x", 4): "79d9ba536e499ff0", ("pmul1x", 4.5): "62c17e5462268df4",
    ("pmul1x", 5): "8829e7991f56a46c",
    ("pmul1x-f16", 5.5): "77a36b43b71e4c6b", ("pmul1x-f16", 6): "aebf5b38d2a71e33",
}


def widths(codebook):
    pair = codebook.removesuffix("-f16") in ("pmcgx", "pmul1x")
    top = 6 if codebook.endswith("-f16") else 5
    step = 0.5 if pair else 1
    return [step * i for i in range(1, int(top / step) + 1)]


ALL = [(cb, K) for base in ("mcg", "mul1", "pmcgx", "pmul1x") for cb in (base, base + "-f16") for K in widths(cb)]


@pytest.mark.kernels_ci
@pytest.mark.parametrize("cb,K", sorted(SPEC_TILES))
def test_spec_tile(cb, K, device):
    n = int(32 * K)
    raw = torch.tensor([(j * 37 + 11) % 256 for j in range(n)], dtype=torch.uint8, device=device).view(1, n)
    v = exlr8.decode_tiles(raw, K, cb).reshape(-1).cpu()
    assert hashlib.sha256(v.numpy().tobytes()).hexdigest()[:16] == SPEC_TILES[(cb, K)]


@pytest.mark.kernels_ci
@pytest.mark.parametrize("cb,K", ALL)
def test_decode_matches_reference(cb, K, device):
    g = torch.Generator().manual_seed(1)
    raw = torch.randint(0, 256, (24, int(32 * K)), dtype=torch.uint8, generator=g)
    want = ref.decode_tiles(raw, K, cb)
    got = exlr8.decode_tiles(raw.to(device), K, cb).cpu()
    assert torch.equal(got, want)


def coded_matrix(n_in, n_out, K, cb, seed=2):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 256, (n_in // 16, n_out // 16, int(32 * K)), dtype=torch.uint8, generator=g)
    suh = (torch.rand(n_in, generator=g) + 0.5) * torch.where(torch.rand(n_in, generator=g) < 0.5, -1.0, 1.0)
    svh = (torch.rand(n_out, generator=g) + 0.5) * 0.01
    T = ref.decode_tiles(codes.view(-1, int(32 * K)), K, cb).view(n_in // 16, n_out // 16, 16, 16)
    T = T.permute(0, 2, 1, 3).reshape(n_in, n_out)
    return codes, suh.half(), svh.half(), ref.reconstruct(T, suh.half(), svh.half())


@pytest.mark.kernels_ci
@pytest.mark.parametrize("cb,K", [("mcg", 2), ("mul1", 4), ("pmcgx", 3.5), ("pmul1x-f16", 6)])
def test_decode_grid_and_dequantize(cb, K, device):
    codes, suh, svh, W = coded_matrix(256, 384, K, cb)
    T = exlr8.decode(codes.to(device), K, cb).cpu()
    want_T = ref.decode_tiles(codes.view(-1, int(32 * K)), K, cb).view(16, 24, 16, 16).permute(0, 2, 1, 3)
    assert torch.equal(T, want_T.reshape(256, 384))
    got = exlr8.dequantize(codes.to(device), K, cb, suh.to(device), svh.to(device), torch.float32).cpu()
    torch.testing.assert_close(got, W, rtol=1e-5, atol=1e-6)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("rows", [1, 3, 8, 33])
@pytest.mark.parametrize("cb,K", [("mcg", 2), ("mul1", 3), ("pmcgx", 4.5), ("pmul1x", 2)])
def test_linear(cb, K, rows, device):
    codes, suh, svh, W = coded_matrix(512, 256, K, cb, seed=rows)
    x = torch.randn(rows, 512, generator=torch.Generator().manual_seed(rows))
    want = x @ W
    got = exlr8.linear(x.to(device), codes.to(device), K, cb, suh.to(device), svh.to(device)).cpu()
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4 * want.abs().max().item())
    got16 = exlr8.linear(x.to(device, torch.bfloat16), codes.to(device), K, cb, suh.to(device), svh.to(device))
    torch.testing.assert_close(got16.float().cpu(), want, rtol=3e-2, atol=3e-2 * want.abs().max().item())


@pytest.mark.kernels_ci
def test_hadamard_128(device):
    x = torch.randn(5, 384, generator=torch.Generator().manual_seed(3))
    H = ref.hadamard(128)
    want = (x.view(5, 3, 128) @ H).view(5, 384)
    torch.testing.assert_close(exlr8.hadamard_128(x.to(device)).cpu(), want, rtol=1e-5, atol=1e-5)


@pytest.mark.kernels_ci
@pytest.mark.parametrize("proj", ["gate", "down"])
def test_expert_codes(proj, device):
    H, U, K = 256, 3, 2
    tile = 32 * K
    units = torch.randint(0, 256, (U, H * 16 * K), dtype=torch.uint8, generator=torch.Generator().manual_seed(4))
    codes = exlr8.expert_codes(units, proj, K)
    if proj == "gate":      # FORMAT.md: unit u, tile (k16, c) at byte (8 k16 + c) 32K; col16 = 8u + c
        assert codes.shape == (H // 16, 8 * U, tile)
        k16, u, c = 5, 2, 3
        assert torch.equal(codes[k16, 8 * u + c], units[u, (8 * k16 + c) * tile:(8 * k16 + c + 1) * tile])
    else:                   # tile (b, r, c) at byte (64b + 8r + c) 32K; k16 = 8u + r, col16 = 8b + c
        assert codes.shape == (8 * U, H // 16, tile)
        u, b, r, c = 1, 1, 6, 2
        at = (64 * b + 8 * r + c) * tile
        assert torch.equal(codes[8 * u + r, 8 * b + c], units[u, at:at + tile])


@pytest.mark.kernels_ci
def test_bad_width_is_refused():
    with pytest.raises(ValueError):
        exlr8.codebook_id("q4")
    codes = torch.zeros(1, 1, 16 * 9, dtype=torch.uint8)
    with pytest.raises(ValueError):
        exlr8.decode(codes, 4.5, "mul1")      # half widths are for the pair codebooks only
