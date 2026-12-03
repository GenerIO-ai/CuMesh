"""Source-only regression coverage for merge-and-reparameterize island repair.

Requires the rebuilt CuMesh extensions.
"""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from cumesh import Atlas, CuMesh
from cumesh.cumesh import _flatten_repair_chart, _fix_uv_chart_record
from cumesh.repair_uv import repair_small_islands, count_uv_islands, optimize_repaired_island


def record(positions, faces, vmaps, uvs=None, index=0):
    positions = np.asarray(positions, dtype=np.float32)
    return {
        "chart_index": index,
        "source_chart_index": index,
        "positions": positions,
        "faces": np.asarray(faces, dtype=np.int32),
        "vmaps": np.asarray(vmaps, dtype=np.int32),
        "uvs": np.asarray(positions[:, :2] if uvs is None else uvs, dtype=np.float32),
    }


def square_and_triangle():
    return [
        record([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
               [[0, 1, 2], [0, 2, 3]], [0, 1, 2, 3]),
        record([[0, 0, 0], [1, 0, 0], [0, -1, 0]],
               [[0, 1, 2]], [4, 5, 6], [[0, 0], [0.01, 0], [0, 0.01]], index=1),
    ]


class CpuChartFixture:
    """Feed charting output into the real UV pipeline without GPU execution."""

    def __init__(self):
        records = square_and_triangle()
        self.vertices = torch.from_numpy(np.concatenate([r["positions"] for r in records]))
        self.faces = torch.tensor([[0, 1, 2], [0, 2, 3], [4, 5, 6]], dtype=torch.int32)
        self.num_vertices, self.num_faces = 7, 3

    def normalize(self, **kwargs):
        pass

    def compute_charts(self, **kwargs):
        pass

    def read(self):
        return self.vertices, self.faces

    def read_atlas_charts(self):
        return (2, torch.tensor([0, 0, 1], dtype=torch.int32), torch.arange(7, dtype=torch.int32),
                self.faces.clone(), torch.tensor([0, 4, 7], dtype=torch.int32),
                torch.tensor([0, 2, 3], dtype=torch.int32))


class UvRepairTests(unittest.TestCase):
    def repair(self, records, minimum=3):
        atlas = Atlas()
        flatten = Mock(side_effect=lambda points, faces: _flatten_repair_chart(atlas, points, faces, "project"))
        output, stats = repair_small_islands(atlas, records, minimum, flatten)
        return output, stats, flatten

    def assert_source_faces_preserved(self, before, after):
        def corners(records):
            return sorted(tuple(face) for r in records for face in r["vmaps"][r["faces"]].tolist())
        self.assertEqual(corners(before), corners(after))

    def test_reflatten_whole_group_preserves_distinct_source_ids(self):
        before = square_and_triangle()
        output, stats, flatten = self.repair(before)
        self.assertEqual(len(output), 1)
        self.assertEqual(stats["repair_merges"], 1)
        self.assertEqual(stats["repair_undersized_after"], 0)
        self.assertEqual(flatten.call_count, 1)
        self.assertEqual(len(flatten.call_args.args[1]), 3)
        self.assert_source_faces_preserved(before, output)
        self.assertEqual(set(output[0]["vmaps"]), set(range(7)))
        self.assertEqual(count_uv_islands(output[0]["positions"], output[0]["uvs"], output[0]["faces"], 3), (1, 0))

    def test_group_multiple_tiny_islands_before_one_flatten_call(self):
        before = [
            record([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], [0, 1, 2]),
            record([[0, 0, 0], [1, 0, 0], [1, -1, 0]], [[0, 1, 2]], [3, 4, 5], index=1),
            record([[1, 0, 0], [1, -1, 0], [2, -1, 0]], [[0, 1, 2]], [6, 7, 8], index=2),
        ]
        output, stats, flatten = self.repair(before)
        self.assertEqual(stats["repair_merges"], 2)
        self.assertEqual(flatten.call_count, 1)
        self.assertEqual(len(output[0]["faces"]), 3)
        self.assert_source_faces_preserved(before, output)

    def test_disconnected_component_keeps_uvs_without_aborting(self):
        triangle = record([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], [0, 1, 2])
        flatten = Mock(side_effect=AssertionError("unmergeable islands should retain their UVs"))
        output, stats = repair_small_islands(Atlas(), [triangle], 3, flatten)
        flatten.assert_not_called()
        self.assertEqual(stats["repair_unmergeable_islands"], 1)
        self.assertEqual(stats["repair_undersized_after"], 1)
        self.assert_source_faces_preserved([triangle], output)
        np.testing.assert_array_equal(output[0]["uvs"], triangle["uvs"])

    def test_non_manifold_edge_connects_all_incident_faces(self):
        records = [
            record([[0, 0, 0], [1, 0, 0], [0, float(i + 1), 1]], [[0, 1, 2]],
                   [3 * i, 3 * i + 1, 3 * i + 2], index=i)
            for i in range(3)
        ]
        output, stats, flatten = self.repair(records)
        self.assertEqual(stats["repair_merges"], 2)
        self.assertGreater(stats["repair_non_manifold_edges"], 0)
        self.assertEqual(flatten.call_count, 1)
        self.assert_source_faces_preserved(records, output)

    def test_overlapping_coplanar_groups_merge_then_untangle(self):
        before = [
            record([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], [0, 1, 2]),
            record([[0, 0, 0], [1, 0, 0], [0, 2, 0]], [[0, 1, 2]], [3, 4, 5], index=1),
        ]
        output, stats, flatten = self.repair(before, minimum=2)
        self.assertEqual(stats["repair_merges"], 1)
        self.assertEqual(flatten.call_count, 1)
        fixed, info, _ = _fix_uv_chart_record(Atlas(), output[0], 1)
        self.assertGreater(info["overlap_pairs"], 0)
        self.assertEqual(info["remaining_pairs"], 0)
        self.assertEqual(len(fixed), 1)
        self.assert_source_faces_preserved(before, fixed)

    def test_nearby_endpoints_merge_without_changing_geometry(self):
        before = square_and_triangle()
        before[1]["positions"][:2, 0] += 2e-7
        output, stats, flatten = self.repair(before)
        self.assertEqual(stats["repair_merges"], 1)
        self.assertEqual(flatten.call_count, 1)
        self.assertEqual(stats["repair_undersized_after"], 0)
        self.assert_source_faces_preserved(before, output)
        original_positions = np.concatenate([r["positions"] for r in before])
        np.testing.assert_array_equal(output[0]["positions"], original_positions[output[0]["vmaps"]])

    def test_invalid_selected_parameterization_retains_original_islands(self):
        def collapsed(points, faces):
            return np.zeros((len(points), 2), dtype=np.float32), faces, np.arange(len(points))
        flatten = Mock(side_effect=collapsed)
        before = square_and_triangle()
        output, stats = repair_small_islands(Atlas(), before, 3, flatten)
        self.assertEqual(flatten.call_count, 1)
        self.assertEqual(stats["repair_failed_groups"], 1)
        self.assertEqual(stats["repair_merges"], 0)
        self.assertEqual(stats["repair_undersized_after"], 2)
        self.assert_source_faces_preserved(before, output)

    def test_failed_group_does_not_cancel_other_merges(self):
        before = square_and_triangle()
        other = square_and_triangle()
        for chart in other:
            chart["positions"] = chart["positions"] + np.array([10, 0, 0], dtype=np.float32)
            chart["vmaps"] += 7
            chart["chart_index"] += 2
            chart["source_chart_index"] += 2
        before += other
        atlas = Atlas()
        def flatten(points, faces):
            if points[:, 0].min() < 5:
                raise RuntimeError("one selected-method failure")
            return _flatten_repair_chart(atlas, points, faces, "project")
        output, stats = repair_small_islands(atlas, before, 3, flatten)
        self.assertEqual(stats["repair_failed_groups"], 1)
        self.assertEqual(stats["repair_merges"], 1)
        self.assert_source_faces_preserved(before, output)

    def test_project_repair_never_invokes_native_parameterizers(self):
        atlas = Atlas()
        with patch.object(atlas, "_parameterize_lscm_batch", side_effect=AssertionError("unexpected parameterizer")):
            repair_small_islands(
                atlas, square_and_triangle(), 3,
                lambda points, faces: _flatten_repair_chart(atlas, points, faces, "project"),
            )

    def test_lscm_explicitly_disables_tutte(self):
        atlas = Atlas()
        points = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.asarray([[0, 1, 2]], dtype=np.int32)
        batch = (torch.from_numpy(points[:, :2].copy()), torch.from_numpy(faces),
                 torch.arange(3, dtype=torch.int32), None, None, torch.tensor([True]), None, None)
        with patch("cumesh.cumesh.flatten_lscm_charts", return_value=batch) as flatten:
            _flatten_repair_chart(atlas, points, faces, "lscm")
        self.assertIs(flatten.call_args.kwargs["flatten_tutte"], False)

    def test_optimizer_can_introduce_overlaps_for_final_validation_to_report(self):
        output, _, _ = self.repair(square_and_triangle())
        chart = output[0]
        atlas = Atlas()
        def fold(positions, uvs, faces):
            uvs[faces[-1, 2]] = uvs[faces[0, 2]]
            return True
        with patch.object(atlas, "_optimize_uv_distortion", side_effect=fold):
            changed = optimize_repaired_island(atlas, chart)
        self.assertTrue(changed)
        validation = atlas._validate_uv(torch.from_numpy(chart["uvs"]), torch.from_numpy(chart["faces"]))
        self.assertFalse(validation["valid"])
        self.assertEqual(validation["issue"], "overlap")

    def test_optimizer_keeps_coincident_uv_endpoints_together(self):
        output, _, _ = self.repair(square_and_triangle())
        chart = output[0]
        atlas = Atlas()
        def translate(positions, uvs, faces):
            uvs.add_(0.25)
            return True
        with patch.object(atlas, "_optimize_uv_distortion", side_effect=translate):
            changed = optimize_repaired_island(atlas, chart)
        self.assertTrue(changed)
        for a, b in ((0, 4), (1, 5)):
            np.testing.assert_array_equal(chart["uvs"][chart["vmaps"] == a], chart["uvs"][chart["vmaps"] == b])

    def test_public_pipeline_optimizes_before_fixing_once_and_preserves_faces(self):
        mesh = CpuChartFixture()
        events = []
        def repair(*args):
            events.append("repair")
            return repair_small_islands(*args)
        def fix(*args):
            events.append("fix")
            return _fix_uv_chart_record(*args)
        def optimize(atlas, chart):
            events.append("optimize")
            # Make fixing necessary: optimization folds the appended triangle
            # into the square. The one subsequent fix must see these UVs.
            chart["uvs"][chart["faces"][-1, 2]] = chart["uvs"][chart["faces"][0, 2]]
            chart["uvs"] = chart["uvs"] + np.float32(0.25)
            return True
        with patch("cumesh.cumesh.repair_small_islands", side_effect=repair), \
                patch("cumesh.cumesh._fix_uv_chart_record", side_effect=fix), \
                patch("cumesh.cumesh.optimize_repaired_island", side_effect=optimize):
            vertices, faces, uvs, _, vmaps, stats = CuMesh.uv_unwrap(
                mesh, flatten=["project"], min_island_triangles=3,
                xatlas_pack_charts_kwargs={"resolution": 128}, return_vmaps=True, return_stats=True,
            )
        self.assertEqual(events, ["repair", "optimize", "fix"])
        self.assertEqual(stats["repair_merges"], 1)
        self.assertEqual(stats["fix_islands_before"], 1)
        self.assertEqual(stats["fix_islands_after"], 1)
        self.assertTrue(stats["fix_enabled"])
        self.assertGreater(stats["self_overlap_pairs"], 0)
        self.assertGreater(stats["fix_repaired_triangles"], 0)
        self.assertEqual(stats["fix_remaining_pairs"], 0)
        self.assertEqual(stats["final_island_count"], 1)
        self.assertEqual(stats["final_undersized_islands"], 0)
        self.assertTrue(stats["uv_validation_passed"])
        self.assertTrue(stats["atlas_complete"])
        self.assertEqual(sorted(map(tuple, vmaps[faces.long()].tolist())), sorted(map(tuple, mesh.faces.tolist())))
        torch.testing.assert_close(vertices, mesh.vertices[vmaps.long()])
        self.assertTrue(torch.isfinite(uvs).all())

    def test_disabling_fix_skips_both_repairs_and_partitioning_and_keeps_optimization(self):
        mesh = CpuChartFixture()
        def optimize(atlas, chart):
            chart["uvs"] = chart["uvs"] + np.float32(0.25)
            return True
        with patch("cumesh.cumesh._fix_uv_chart_record") as fix, \
                patch("cumesh.cumesh.optimize_repaired_island", side_effect=optimize) as optimizer:
            _, faces, uvs, _, stats = CuMesh.uv_unwrap(
                mesh, flatten=["project"], min_island_triangles=3, fix_overlaps=False,
                xatlas_pack_charts_kwargs={"resolution": 128}, return_stats=True,
            )
        fix.assert_not_called()
        optimizer.assert_called_once()
        self.assertFalse(stats["fix_enabled"])
        self.assertEqual(stats["overlap_split_charts"], 0)
        self.assertEqual(stats["fix_seconds"], 0)
        self.assertIsNone(stats["fix_islands_after"])
        self.assertEqual(stats["distortion_optimized_charts"], 1)
        self.assertEqual(len(faces), 3)
        self.assertTrue(torch.isfinite(uvs).all())

    def test_public_pipeline_returns_uvs_when_minimum_cannot_be_met(self):
        mesh = CpuChartFixture()
        mesh.vertices[4:, 0] += 10
        vertices, faces, uvs, _, vmaps, stats = CuMesh.uv_unwrap(
            mesh, flatten=["project"], min_island_triangles=3,
            xatlas_pack_charts_kwargs={"resolution": 128}, return_vmaps=True, return_stats=True,
        )
        self.assertEqual(stats["repair_unmergeable_islands"], 2)
        self.assertEqual(stats["final_undersized_islands"], 2)
        self.assertEqual(len(faces), 3)
        torch.testing.assert_close(vertices, mesh.vertices[vmaps.long()])
        self.assertTrue(torch.isfinite(uvs).all())

    def test_public_pipeline_retains_uvs_when_grouping_fails(self):
        mesh = CpuChartFixture()
        with patch("cumesh.cumesh.repair_small_islands", side_effect=RuntimeError("grouping failure")):
            _, faces, uvs, _, stats = CuMesh.uv_unwrap(
                mesh, flatten=["project"], min_island_triangles=3,
                xatlas_pack_charts_kwargs={"resolution": 128}, return_stats=True,
            )
        self.assertTrue(stats["repair_failed"])
        self.assertEqual(len(faces), 3)
        self.assertTrue(torch.isfinite(uvs).all())

    def test_final_validation_failure_reports_and_returns_uvs(self):
        validation = {"valid": False, "issue": "overlap", "out_of_range_values": 0}
        with patch("cumesh.cumesh._validate_uv_output", return_value=validation):
            _, faces, uvs, _, stats = CuMesh.uv_unwrap(
                CpuChartFixture(), flatten=["project"], min_island_triangles=3,
                xatlas_pack_charts_kwargs={"resolution": 128}, return_stats=True,
            )
        self.assertFalse(stats["uv_validation_passed"])
        self.assertEqual(len(faces), 3)
        self.assertTrue(torch.isfinite(uvs).all())

    def test_repair_accepts_only_one_selected_non_tutte_method(self):
        for methods in (["project", "lscm"], ["tutte"], []):
            with self.assertRaises(ValueError):
                CuMesh.uv_unwrap(CpuChartFixture(), flatten=methods, min_island_triangles=3)


if __name__ == "__main__":
    unittest.main()
