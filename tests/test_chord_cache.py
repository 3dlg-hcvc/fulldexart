"""Only the shared field, before pair-specific choices, can be reused."""
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fulldexart.grasp_synthesis.chord_cache import shared_field


class ChordCacheTests(unittest.TestCase):
    def test_concurrent_and_changed_inputs(self):
        calls = []
        inputs = dict(episode='a', ctx=dict(delta=.2), P=np.arange(12.).reshape(4, 3))

        def compute():
            calls.append(True)
            return dict(P=inputs['P'].copy(), terms=dict(gate=np.arange(4)), picked=[1, 2],
                        pick_why={1: 'first'}, contact_area=None), np.array([True, False])

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, FULLDEXART_CHORD_CACHE=tmp):
            with ThreadPoolExecutor(3) as pool:
                results = list(pool.map(lambda _: shared_field(inputs, compute), range(3)))
            self.assertEqual(len(calls), 1)
            for field, ok in results:
                self.assertEqual(field['picked'], [1, 2])
                self.assertEqual(field['pick_why'], {1: 'first'})
                np.testing.assert_array_equal(ok, [True, False])
                np.testing.assert_array_equal(field['terms']['gate'], np.arange(4))
                np.testing.assert_array_equal(field['P'], inputs['P'])
                field['picked'].clear()
                field['P'][:] = 0
            inputs['P'][0, 0] += 1
            shared_field(inputs, compute)
            shared_field(dict(inputs, ctx=dict(delta=.3)), compute)
            self.assertEqual(len(calls), 3)
