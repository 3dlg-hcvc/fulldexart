"""Warp backend for repeated static closed-mesh distance queries.

The signed-distance backend of ``contact.solve_molded_proxy`` on CUDA devices (the torch
implementation serves other devices): the mesh, objective, weights, contacts and
optimizer are the same for both.

The triangle mesh is static during one hand solve, so its Warp BVH and fast
winding-number hierarchy are built once.  The custom PyTorch autograd function
returns the same fixed-closest-triangle signed-distance derivative as the Torch
implementation: sign * normalize(point - closest_point).  The inside sign and
closest-face selection are discrete in both implementations.
"""
from __future__ import annotations

import time

import numpy as np
import torch


try:
    import warp as wp
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The Warp surface backend requires `warp-lang`."
    ) from exc


@wp.kernel
def _closed_mesh_signed_distance(
    mesh_id: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    signed_distance: wp.array(dtype=wp.float32),
    distance_gradient: wp.array(dtype=wp.vec3),
):
    index = wp.tid()
    point = points[index]
    # The current Torch path uses generalized winding only as a detached sign
    # classifier.  Warp's fast winding-number query is the corresponding BVH-backed
    # classifier; accuracy=2 and threshold=0.5 are Warp's documented defaults.
    query = wp.mesh_query_point_sign_winding_number(
        mesh_id, point, 1.0e6, 2.0, 0.5)
    if query.result:
        closest = wp.mesh_eval_position(
            mesh_id, query.face, query.u, query.v)
        delta = point - closest
        distance = wp.length(delta)
        sign = wp.where(query.sign < 0.0, -1.0, 1.0)
        signed_distance[index] = sign * distance
        if distance > 1.0e-12:
            distance_gradient[index] = sign * delta / distance
        else:
            distance_gradient[index] = wp.vec3(0.0, 0.0, 0.0)
    else:
        # ``max_dist`` is intentionally enormous, so this only protects against an
        # empty/fully-degenerate mesh.  Construction rejects those meshes first.
        signed_distance[index] = 1.0e6
        distance_gradient[index] = wp.vec3(0.0, 0.0, 0.0)


class _WarpSignedDistance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points: torch.Tensor, field: "WarpClosedMeshSDF"):
        contiguous = points.detach().contiguous()
        signed = torch.empty(
            len(contiguous), dtype=torch.float32, device=contiguous.device)
        gradient = torch.empty_like(contiguous)
        field._launch(contiguous, signed, gradient)
        ctx.save_for_backward(gradient)
        return signed

    @staticmethod
    def backward(ctx, output_gradient: torch.Tensor):
        (distance_gradient,) = ctx.saved_tensors
        return output_gradient.contiguous()[:, None] * distance_gradient, None


class WarpClosedMeshSDF:
    """One reusable Warp BVH/winding hierarchy for a static triangle mesh."""

    def __init__(self, vertices, faces, device):
        torch_device = torch.device(device)
        if torch_device.type != "cuda":
            raise ValueError(
                "The Warp backend is CUDA-only; use surface_backend='torch' "
                "on CPU."
            )
        if torch_device.index is None:
            torch_device = torch.device("cuda", torch.cuda.current_device())
        vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"Expected mesh vertices shaped (V, 3), got {vertices.shape}")
        if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
            raise ValueError(f"Expected nonempty triangle faces shaped (F, 3), got {faces.shape}")

        wp.init()
        self.device = wp.device_from_torch(torch_device)
        start = time.perf_counter()
        self.points = wp.array(vertices, dtype=wp.vec3, device=self.device)
        self.indices = wp.array(
            faces.reshape(-1), dtype=wp.int32, device=self.device)
        self.mesh = wp.Mesh(
            points=self.points,
            indices=self.indices,
            support_winding_number=True,
        )
        # The constructor launches device work; synchronize once so the build time is
        # complete and never counted in the first optimizer iteration.
        wp.synchronize_device(self.device)
        self.build_seconds = time.perf_counter() - start
        self.n_vertices = int(len(vertices))
        self.n_faces = int(len(faces))

    def _launch(self, points, signed, gradient):
        # Run on PyTorch's current stream.  This gives correct ordering without a
        # device-wide synchronization between MANO and the Warp surface query.
        stream = wp.stream_from_torch(torch.cuda.current_stream(points.device))
        with wp.ScopedStream(stream):
            wp.launch(
                kernel=_closed_mesh_signed_distance,
                dim=len(points),
                inputs=[
                    self.mesh.id,
                    wp.from_torch(
                        points, dtype=wp.vec3, requires_grad=False,
                        return_ctype=True),
                ],
                outputs=[
                    wp.from_torch(
                        signed, dtype=wp.float32, requires_grad=False,
                        return_ctype=True),
                    wp.from_torch(
                        gradient, dtype=wp.vec3, requires_grad=False,
                        return_ctype=True),
                ],
                device=self.device,
                stream=stream,
            )

    def signed_distance(self, points: torch.Tensor) -> torch.Tensor:
        if points.device.type != "cuda":
            raise ValueError("WarpClosedMeshSDF received non-CUDA query points")
        if points.dtype != torch.float32:
            points = points.float()
        return _WarpSignedDistance.apply(points, self)

    __call__ = signed_distance
