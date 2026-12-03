"""Chart merge configuration and GPU geometry regressions; rebuild first."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from cumesh import CuMesh


class ChartMergeParameterTests(unittest.TestCase):
    def test_compute_charts_forwards_defaults_and_explicit_values(self):
        mesh = SimpleNamespace(cu_mesh=Mock())
        CuMesh.compute_charts(mesh)
        self.assertEqual(mesh.cu_mesh.compute_charts.call_args.args[-2:], (32,0.8))
        CuMesh.compute_charts(mesh, chart_merge_target=16, chart_merge_strength=1)
        self.assertEqual(mesh.cu_mesh.compute_charts.call_args.args[-2:], (16,1.0))

    def test_invalid_parameters_are_rejected_before_native_charting(self):
        cases = [
            {"chart_merge_target": value} for value in (True,0,1,2.5,"64",2**31)
        ] + [
            {"chart_merge_strength": value}
            for value in (True,-0.1,1.1,float("nan"),float("inf"),float("-inf"),"0.5")
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                mesh = SimpleNamespace(cu_mesh=Mock(), normalize=Mock())
                with self.assertRaises((ValueError,TypeError)):
                    CuMesh.compute_charts(mesh, **kwargs)
                mesh.cu_mesh.compute_charts.assert_not_called()
                # Invalid kwargs must not be swallowed by uv_unwrap's
                # best-effort chart-generation error handler.
                with self.assertRaises((ValueError,TypeError)):
                    CuMesh.uv_unwrap(mesh, compute_charts_kwargs=kwargs)
                mesh.normalize.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA and rebuilt extensions")
class GpuChartMergeTests(unittest.TestCase):
    def make_mesh(self, isolated=False):
        # Two planar quads sharing a fold. The planar pairs have zero cost;
        # joining the two resulting charts has a 45-degree cone half-angle.
        vertices = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[1,1,1],[0,1,1]]
        faces = [[0,1,2],[0,2,3],[3,2,4],[3,4,5]]
        if isolated:
            # Coincident positions with distinct indices do not supply an edge.
            vertices += vertices[:3]
            faces.append([6,7,8])
        mesh = CuMesh()
        mesh.init(torch.tensor(vertices,dtype=torch.float32,device="cuda"),
                  torch.tensor(faces,dtype=torch.int32,device="cuda"))
        return mesh

    def sizes(self, mesh):
        count, chart_ids, _, _, _, _ = mesh.read_atlas_charts()
        return sorted(torch.bincount(chart_ids.cpu().long(),minlength=count).tolist())

    def compute(self, **kwargs):
        mesh = self.make_mesh()
        mesh.compute_charts(threshold_cone_half_angle_rad=math.radians(30),
                            global_iterations=1, refine_iterations=0, **kwargs)
        return self.sizes(mesh)

    def test_defaults_allow_a_merge_rejected_with_zero_strength(self):
        self.assertEqual(self.compute(chart_merge_strength=0),[2,2])
        self.assertEqual(self.compute(),[4])

    def test_counts_refresh_after_the_planar_pairs_merge(self):
        self.assertEqual(self.compute(chart_merge_target=2,chart_merge_strength=0.5),[2,2])
        self.assertEqual(self.compute(chart_merge_target=64,chart_merge_strength=0.5),[4])

    def test_strength_one_makes_singleton_merges_free(self):
        mesh = CuMesh()
        mesh.init(torch.tensor([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=torch.float32,device="cuda"),
                  torch.tensor([[0,1,2],[1,0,3]],dtype=torch.int32,device="cuda"))
        mesh.compute_charts(threshold_cone_half_angle_rad=0,global_iterations=1,
                            chart_merge_strength=1)
        self.assertEqual(self.sizes(mesh),[2])

    def test_coincident_positions_without_a_shared_edge_do_not_merge(self):
        mesh = self.make_mesh(isolated=True)
        before_vertices, before_faces = mesh.read()
        mesh.compute_charts(global_iterations=1,chart_merge_strength=1)
        self.assertEqual(self.sizes(mesh),[1,4])
        after_vertices, after_faces = mesh.read()
        torch.testing.assert_close(before_vertices,after_vertices)
        torch.testing.assert_close(before_faces,after_faces)

    def test_native_six_argument_calls_use_the_same_defaults(self):
        mesh = self.make_mesh()
        mesh.cu_mesh.compute_charts(math.radians(30),0,1,1.0,0.0,0.0)
        self.assertEqual(self.sizes(mesh),[4])


if __name__ == "__main__":
    unittest.main()
