"""Local UV untangling and connected partitioning; requires rebuilt extensions."""

import unittest

import numpy as np
import torch

from cumesh import Atlas
from cumesh.cumesh import _fix_uv_chart_record
from cumesh.repair_uv import count_uv_islands


def chart(positions, faces, uvs, vertex_ids=None):
    positions = np.asarray(positions, dtype=np.float32)
    result = {
        "chart_index": 0,
        "source_chart_index": 0,
        "positions": positions,
        "uvs": np.asarray(uvs, dtype=np.float32),
        "faces": np.asarray(faces, dtype=np.int32),
        "vmaps": np.arange(len(positions), dtype=np.int32),
    }
    if vertex_ids is not None:
        result["repair_vertices"] = np.asarray(vertex_ids, dtype=np.int64)
    return result


def folded_strip(width=8, duplicate_corners=False):
    """Two connected rows project onto each other, with a conflict per cell."""
    positions = [[x, y, 0] for y in range(3) for x in range(width + 1)]
    uvs = [[x, 1 if y == 1 else 0] for y in range(3) for x in range(width + 1)]
    faces = []
    for y in range(2):
        for x in range(width):
            a = y * (width + 1) + x
            b, c, d = a + 1, a + width + 2, a + width + 1
            faces.extend([[a, b, c], [a, c, d]])
    result = chart(positions, faces, uvs)
    if duplicate_corners:
        ids = result["faces"].reshape(-1)
        result = chart(result["positions"][ids], np.arange(len(ids)).reshape(-1, 3),
                       result["uvs"][ids], ids)
    return result


class UvFixTests(unittest.TestCase):
    def fix(self, before, minimum=8):
        atlas = Atlas()
        original_uvs = before["uvs"].copy()
        output, stats, _ = _fix_uv_chart_record(atlas, before, 1, minimum)
        self.assertFalse(stats["failed"])
        self.assertFalse(stats["limited"])
        self.assertEqual(stats["islands_after"], len(output))
        self.assertEqual(sum(len(r["faces"]) for r in output), len(before["faces"]))
        expected = sorted(map(tuple, before["vmaps"][before["faces"]].tolist()))
        actual = sorted(tuple(face) for r in output for face in r["vmaps"][r["faces"]].tolist())
        self.assertEqual(actual, expected)
        for record in output:
            valid = atlas._validate_uv(torch.from_numpy(record["uvs"]), torch.from_numpy(record["faces"]))
            self.assertTrue(valid["valid"], valid)
            count, _ = count_uv_islands(record["positions"], record["uvs"], record["faces"], minimum)
            self.assertEqual(count, 1)
            np.testing.assert_array_equal(record["positions"], before["positions"][record["vmaps"]])
        np.testing.assert_array_equal(before["uvs"], original_uvs)
        return output, stats

    def test_many_overlap_zones_do_not_fragment_into_singletons(self):
        output, stats = self.fix(folded_strip())
        self.assertEqual(stats["islands_before"], 1)
        self.assertLessEqual(stats["islands_after"], 2)
        self.assertEqual(stats["undersized_after"], 0)
        self.assertTrue(all(len(r["faces"]) >= 8 for r in output))

    def test_duplicate_source_indices_do_not_break_surface_connections(self):
        output, stats = self.fix(folded_strip(duplicate_corners=True))
        self.assertLessEqual(len(output), 2)
        self.assertEqual(stats["undersized_after"], 0)
        for record in output:
            for vertex in np.unique(record["repair_vertices"]):
                aliases = record["uvs"][record["repair_vertices"] == vertex]
                np.testing.assert_array_equal(aliases, np.broadcast_to(aliases[0], aliases.shape))

    def test_face_order_does_not_fragment_the_folded_sheets(self):
        before = folded_strip()
        before["faces"] = before["faces"][::-1].copy()
        output, _ = self.fix(before)
        self.assertLessEqual(len(output), 2)

    def test_repeat_check_preserves_each_valid_connected_patch(self):
        output, _ = self.fix(folded_strip())
        atlas = Atlas()
        for record in output:
            repeated, stats, _ = _fix_uv_chart_record(atlas, record, 10, 8)
            self.assertEqual(len(repeated), 1)
            self.assertEqual(stats["overlap_pairs"], 0)
            self.assertEqual(stats["islands_before"], 1)
            self.assertEqual(stats["islands_after"], 1)

    def test_point_contact_does_not_join_islands(self):
        before = chart([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]],
                       [[0, 1, 2], [0, 3, 4]], [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]])
        output, stats = self.fix(before)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["islands_before"], 2)

    def test_uv_seam_is_preserved_at_matching_surface_endpoints(self):
        before = chart([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]],
                       [[0, 1, 2], [3, 4, 5]], [[0, 0], [1, 0], [1, 1], [2, 0], [3, 1], [2, 1]])
        output, stats = self.fix(before)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["overlap_pairs"], 0)

    def test_overlapping_disconnected_surfaces_stay_separate(self):
        before = chart([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
                       [[0, 1, 2], [3, 4, 5]], [[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [0, 1]])
        output, stats = self.fix(before)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["islands_before"], 2)
        self.assertEqual(stats["overlap_pairs"], 1)

    def test_unavoidable_singletons_are_returned_without_failure(self):
        before = chart([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                        [0, 0, 0], [1, 0, 0], [0, 2, 0],
                        [0, 0, 0], [1, 0, 0], [0, 3, 0]],
                       [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
                       [[0, 0], [1, 0], [0, 1], [0, 0], [1, 0], [0, 2], [0, 0], [1, 0], [0, 3]])
        output, stats = self.fix(before, minimum=3)
        self.assertEqual(len(output), 2)
        self.assertEqual(stats["islands_before"], 1)
        self.assertEqual(stats["undersized_after"], 2)
        self.assertEqual(stats["transferred_faces"], 0)

    def test_free_apex_is_reflected_without_creating_an_island(self):
        before = chart([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 1]],
                       [[0, 1, 2], [1, 0, 3]], [[0, 0], [1, 0], [0, 1], [0, 2]])
        output, stats = self.fix(before, minimum=2)
        self.assertEqual(len(output), 1)
        self.assertEqual(stats["overlap_pairs"], 1)
        self.assertEqual(stats["remaining_pairs"], 0)
        self.assertEqual(stats["repaired_triangles"], 2)
        self.assertEqual(stats["moved_variables"], 1)
        self.assertEqual(stats["split_charts"], 0)
        np.testing.assert_array_equal(output[0]["uvs"][:2], before["uvs"][:2])
        np.testing.assert_array_equal(output[0]["uvs"][2], [0, -1])

    def test_distant_obstruction_rejects_all_local_trials_and_rolls_back(self):
        before = chart([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 2, 1],
                        [-10, -0.001, 5], [10, -0.001, 5], [0, -10, 5]],
                       [[0, 1, 2], [1, 0, 3], [4, 5, 6]],
                       [[0, 0], [1, 0], [0, 1], [0, 2], [-10, -0.001], [10, -0.001], [0, -10]])
        output, stats = self.fix(before, minimum=2)
        self.assertEqual(len(output), 3)
        self.assertEqual(stats["moved_variables"], 0)
        self.assertEqual(stats["remaining_pairs"], 1)
        self.assertGreater(stats["repair_attempts"], 0)
        for record in output:
            np.testing.assert_array_equal(record["uvs"], before["uvs"][record["vmaps"]])


if __name__ == "__main__":
    unittest.main()
