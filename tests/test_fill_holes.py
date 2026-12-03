"""GPU hole-fill winding regressions; run against a rebuilt cumesh._C extension.

    python -m unittest discover -s tests -p test_fill_holes.py -v
"""

from collections import defaultdict
import unittest

import torch


def edge_incidence(faces):
    result = defaultdict(list)
    for fid, (a, b, c) in enumerate(faces.tolist()):
        for start, end in ((a, b), (b, c), (c, a)):
            result[tuple(sorted((start, end)))].append((fid, start, end))
    return result


def open_box(nonplanar=False, reverse=False):
    """A closed box with its square top removed and deliberately scrambled IDs."""
    vertices = torch.tensor([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=torch.float32)
    if nonplanar:
        vertices[4:, 2] = torch.tensor([1.0, 1.25, 0.85, 1.1])
    faces = torch.tensor([
        [0, 2, 1], [0, 3, 2],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ], dtype=torch.int32)
    # Cover all three cyclic face-edge slots, including the third-to-first edge.
    for fid in range(len(faces)):
        faces[fid] = faces[fid].roll(fid % 3)
    if reverse:
        faces = faces[:, [0, 2, 1]]
    permutation = torch.tensor([6, 1, 4, 3, 0, 7, 2, 5])
    old_to_new = permutation.argsort().to(torch.int32)
    return vertices[permutation].contiguous(), old_to_new[faces.long()].contiguous()


def combine(*meshes):
    vertices, faces = [], []
    offset = 0
    for mesh_vertices, mesh_faces in meshes:
        vertices.append(mesh_vertices)
        faces.append(mesh_faces + offset)
        offset += len(mesh_vertices)
    return torch.cat(vertices), torch.cat(faces)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
class FillHolesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cumesh import CuMesh
        cls.mesh_type = CuMesh

    def init_mesh(self, vertices, faces, prime_cache):
        mesh = self.mesh_type()
        mesh.init(vertices.cuda(), faces.cuda())
        if prime_cache:
            # Exercise filling with populated connectivity and normal caches.
            mesh.get_edge_face_adjacency()
            mesh.get_boundary_loops()
            mesh.compute_face_normals()
            mesh.compute_vertex_normals()
        return mesh

    def assert_fill(self, vertices, faces, groups, perimeter=float("inf"), prime_cache=True):
        """groups contains the old boundary edge sets that should be filled."""
        mesh = self.init_mesh(vertices, faces, prime_cache)
        before = edge_incidence(faces)
        expected_edges = set().union(*groups) if groups else set()
        mesh.fill_holes(perimeter)
        out_vertices, out_faces = (t.cpu() for t in mesh.read())
        torch.testing.assert_close(out_faces[:len(faces)], faces, rtol=0, atol=0)
        torch.testing.assert_close(out_vertices[:len(vertices)], vertices, rtol=0, atol=0)
        self.assertEqual(len(out_faces), len(faces) + len(expected_edges))
        self.assertEqual(len(out_vertices), len(vertices) + len(groups))
        after = edge_incidence(out_faces)
        filled = {edge for edge, uses in before.items()
                  if len(uses) == 1 and len(after[edge]) == 2}
        self.assertEqual(filled, expected_edges)

        # Check both old/new seams and every radial edge between new faces.
        for edge, uses in after.items():
            if any(fid >= len(faces) for fid, _, _ in uses):
                self.assertEqual(len(uses), 2, (edge, uses))
                self.assertEqual(uses[0][1:], uses[1][1:][::-1], (edge, uses))
        centers = set()
        for group in groups:
            group_centers = set()
            midpoints = []
            for edge in group:
                self.assertEqual(len(before[edge]), 1)
                new_fid = next(fid for fid, _, _ in after[edge] if fid >= len(faces))
                center, = [v for v in out_faces[new_fid].tolist() if v >= len(vertices)]
                group_centers.add(center)
                midpoints.append(vertices[list(edge)].mean(dim=0))
            self.assertEqual(len(group_centers), 1)
            center, = group_centers
            self.assertNotIn(center, centers)
            centers.add(center)
            # Keep the existing average-of-edge-midpoints center placement.
            torch.testing.assert_close(out_vertices[center], torch.stack(midpoints).mean(dim=0))

        if expected_edges:
            self.assertTrue(all(t.numel() == 0 for t in mesh.read_all_cache().values()))
        mesh.get_edge_face_adjacency()
        mesh.get_boundary_loops()
        mesh.compute_face_normals()
        self.assertEqual(len(mesh.read_edges()), len(after))
        remaining = {edge for edge, uses in after.items() if len(uses) == 1}
        boundary_ids = mesh.read_boundaries().cpu().tolist()
        edges = mesh.read_edges().cpu().tolist()
        self.assertEqual({tuple(sorted(edges[eid])) for eid in boundary_ids}, remaining)
        cache = mesh.read_all_cache()
        offsets = cache["edge2face_offset"].cpu().tolist()
        incident_faces = cache["edge2face"].cpu().tolist()
        self.assertEqual(offsets[-1], 3 * len(out_faces))
        for eid, edge in enumerate(edges):
            expected = sorted(fid for fid, _, _ in after[tuple(sorted(edge))])
            self.assertEqual(sorted(incident_faces[offsets[eid]:offsets[eid + 1]]), expected)
        self.assertEqual(len(mesh.read_face_normals()), len(out_faces))

        # Repeated filling uses rebuilt caches and must leave the closed result alone.
        mesh.fill_holes(perimeter)
        repeated_vertices, repeated_faces = (t.cpu() for t in mesh.read())
        torch.testing.assert_close(repeated_vertices, out_vertices, rtol=0, atol=0)
        torch.testing.assert_close(repeated_faces, out_faces, rtol=0, atol=0)

    @staticmethod
    def boundary(faces):
        return {edge for edge, uses in edge_incidence(faces).items() if len(uses) == 1}

    def test_planar_hole_with_shuffled_vertex_indices(self):
        vertices, faces = open_box()
        # The old sorted-endpoint rule must disagree on some, but not all, edges.
        directions = [uses[0][1] < uses[0][2] for uses in edge_incidence(faces).values()
                      if len(uses) == 1]
        self.assertTrue(any(directions) and not all(directions))
        for prime_cache in (False, True):
            with self.subTest(prime_cache=prime_cache):
                self.assert_fill(vertices, faces, [self.boundary(faces)], prime_cache=prime_cache)

    def test_reversed_existing_windings(self):
        vertices, faces = open_box(reverse=True)
        self.assert_fill(vertices, faces, [self.boundary(faces)])

    def test_multiple_holes_with_different_orientations(self):
        first = open_box()
        vertices, faces = open_box(reverse=True)
        # Proper rotation sends the second hole normal from Z to X.
        vertices = vertices[:, [2, 1, 0]] * torch.tensor([1, 1, -1]) + torch.tensor([4, 0, 0])
        combined_vertices, combined_faces = combine(first, (vertices, faces))
        groups = [self.boundary(first[1]), self.boundary(faces + len(first[0]))]
        self.assert_fill(combined_vertices, combined_faces, groups)

    def test_nonplanar_boundary(self):
        vertices, faces = open_box(nonplanar=True)
        self.assert_fill(vertices, faces, [self.boundary(faces)])

    def test_opposite_holes_on_one_connected_mesh(self):
        vertices, faces = open_box()
        faces = faces[2:].contiguous()  # Remove the bottom as well as the top.
        boundary = self.boundary(faces)
        bottom = {edge for edge in boundary if all(vertices[v, 2] == 0 for v in edge)}
        top = boundary - bottom
        self.assertEqual(len(bottom), 4)
        self.assertEqual(len(top), 4)
        self.assert_fill(vertices, faces, [bottom, top])

    def test_no_holes(self):
        vertices = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32)
        faces = torch.tensor([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=torch.int32)
        self.assert_fill(vertices, faces, [])

    def test_hole_excluded_by_perimeter(self):
        vertices, faces = open_box()
        for threshold in (0.0, 3.9, 4.0):
            with self.subTest(threshold=threshold):
                self.assert_fill(vertices, faces, [], threshold)
        self.assert_fill(vertices, faces, [self.boundary(faces)], 4.01)

    def test_perimeter_selects_only_small_hole(self):
        first = open_box()
        vertices, faces = open_box(reverse=True)
        vertices = 2 * vertices + torch.tensor([4, 0, 0])
        combined_vertices, combined_faces = combine(first, (vertices, faces))
        self.assert_fill(combined_vertices, combined_faces, [self.boundary(first[1])], 6.0)

    def test_inconsistent_boundary_winding_skips_whole_hole(self):
        vertices, faces = open_box()
        faces[3] = faces[3, [0, 2, 1]]
        self.assert_fill(vertices, faces, [])

    def test_unsupported_hole_does_not_prevent_supported_fill(self):
        first = open_box()
        vertices, faces = open_box()
        faces[3] = faces[3, [0, 2, 1]]
        vertices += torch.tensor([4, 0, 0])
        combined_vertices, combined_faces = combine(first, (vertices, faces))
        self.assert_fill(combined_vertices, combined_faces, [self.boundary(first[1])])

    def test_branching_boundary_is_skipped(self):
        # Two disks share one vertex, giving that vertex four boundary edges.
        vertices = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                                 [-1, 0, 0], [0, -1, 0]], dtype=torch.float32)
        faces = torch.tensor([[0, 1, 2], [0, 3, 4]], dtype=torch.int32)
        self.assert_fill(vertices, faces, [])


if __name__ == "__main__":
    unittest.main()
