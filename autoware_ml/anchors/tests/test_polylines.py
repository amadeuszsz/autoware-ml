# Copyright 2026 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the polyline anchors of the online map head."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from jaxtyping import Float

from autoware_ml.anchors import polylines
from autoware_ml.anchors.polylines import PolylineAnchorRecipe
from autoware_ml.datamodule.common.motion import MotionTask
from autoware_ml.datamodule.common.online_map import OnlineMapTargets
from autoware_ml.types.tasks import TaskType

NUM_POINTS = 5


def _split(online_map: OnlineMapTargets | None) -> SimpleNamespace:
    """Training split of one source whose motion task reads the given map elements."""
    motion_task = MotionTask.__new__(MotionTask)
    motion_task.online_map = online_map
    training = SimpleNamespace(
        source=SimpleNamespace(database=SimpleNamespace(version="db")),
        dataset=SimpleNamespace(dataset_tasks={TaskType.MOTION: motion_task}),
    )
    return SimpleNamespace(datasets=lambda task_types: [training])


class TestPolylineAnchors(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.recipe = PolylineAnchorRecipe(
            cache_path=str(Path(tmp.name)),
            num_anchors=2,
            num_points=NUM_POINTS,
            record_stride=1,
            segment_length=4.0,
            iterations=10,
            seed=0,
        )

    def _build(
        self, centroids: Float[np.ndarray, "num_elements 2"], with_map: bool = True
    ) -> Float[np.ndarray, "num_anchors polyline_dims"]:
        online_map = mock.create_autospec(OnlineMapTargets, instance=True) if with_map else None
        with mock.patch.object(polylines, "collect_centroids", lambda *args: centroids):
            return self.recipe.build(_split(online_map))["anchors"]

    def test_the_anchors_are_straight_segments_through_the_clustered_centroids(self) -> None:
        """
        Input: map element centroids in two tight groups around (0, 0) and (10, 5).
        Expected: two straight 4 m polylines along x, centered on the groups.
        """
        rng = np.random.default_rng(0)
        centroids = np.concatenate(
            [rng.normal((0.0, 0.0), 0.01, (10, 2)), rng.normal((10.0, 5.0), 0.01, (10, 2))]
        )
        anchors = self._build(centroids).reshape(2, NUM_POINTS, 2)

        centers = anchors.mean(axis=1)
        order = np.argsort(centers[:, 0])
        np.testing.assert_allclose(centers[order], [[0.0, 0.0], [10.0, 5.0]], atol=0.05)
        np.testing.assert_allclose(anchors[:, -1, 0] - anchors[:, 0, 0], [4.0, 4.0])
        np.testing.assert_allclose(anchors[:, :, 1] - anchors[:, :1, 1], 0.0)

    def test_a_source_without_map_elements_is_refused(self) -> None:
        """
        Input: a source whose motion task reads no map elements.
        Expected: the build raises.
        """
        with self.assertRaisesRegex(ValueError, "reads no map elements"):
            self._build(np.zeros((4, 2)), with_map=False)

    def test_fewer_elements_than_anchors_are_refused(self) -> None:
        """
        Input: one map element for two anchors.
        Expected: the build raises.
        """
        with self.assertRaisesRegex(ValueError, "cannot seed 2 anchors"):
            self._build(np.zeros((1, 2)))
