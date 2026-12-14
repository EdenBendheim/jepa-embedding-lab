import math
import unittest

import torch

from experiments.multiblock_edge_features import quadrant_edge_statistics
from experiments.multiblock_patch_edges import quadrant_patch_edges


class PatchEdgeTests(unittest.TestCase):
    def test_patch_constant_stripes_have_only_crossing_edges(self):
        columns = (torch.arange(32) // 4 % 2 * 255).to(torch.uint8)
        image = columns.reshape(1, 1, 1, 32).expand(1, 3, 32, 32)
        interior, boundary = quadrant_patch_edges(image)
        self.assertTrue(torch.equal(interior, torch.zeros_like(interior)))
        diagonal = 1 / math.sqrt(2)
        # 3 of 15 column starts cross a seam. Conditional on crossing a row or
        # column seam, 45 of 81 diagonal starts cross a column seam.
        expected = torch.tensor([1, 1, 0, 0, diagonal * 45 / 81, diagonal * math.sqrt(45 / 81)])
        torch.testing.assert_close(boundary.reshape(4, 6), expected.repeat(4, 1))

    def test_parts_reconstruct_all_edges_by_neighbor_counts(self):
        images = torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8,
                               generator=torch.Generator().manual_seed(29))
        interior, boundary = (rows.reshape(3, 4, 3, 2).double() for rows in quadrant_patch_edges(images))
        boundary_share = torch.tensor([48/240, 48/240, 162/450], dtype=torch.float64)
        mean = interior[..., 0] * (1 - boundary_share) + boundary[..., 0] * boundary_share
        rms = (interior[..., 1].square() * (1 - boundary_share)
               + boundary[..., 1].square() * boundary_share).sqrt()
        expected = torch.stack((mean, rms), dim=-1).reshape(3, 24)
        torch.testing.assert_close(expected.float(), quadrant_edge_statistics(images), atol=1e-7, rtol=0)
