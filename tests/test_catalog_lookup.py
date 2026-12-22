"""Single-part requests must preserve split filtering and catalog order."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fulldexart.scene import interaction_heuristics as catalog


class CatalogLookupTests(unittest.TestCase):
    def test_only_matching_objects_in_split(self):
        def rows(obj, category, source, model):
            return [dict(id=f'{source}/{model}/7', category=category, part_labels={7: 'door'})]

        with tempfile.TemporaryDirectory() as tmp:
            split = Path(tmp) / 'split.json'
            split.write_text(json.dumps({'train': ['a/s-m', 'a/s-other'], 'test': ['b/s-m']}))
            with (patch.object(catalog.config, 'split_path', return_value=split),
                  patch.object(catalog, '_catalog_groups', return_value=[(rows, ('b', 'a'))]),
                  patch.object(catalog, '_object', return_value={'valid': True}) as load):
                first = catalog.catalog_row('s/m/7', assets='test')
                load.assert_called_once_with('test', 'b', 's', 'm')
                self.assertEqual(first, dict(id='s/m/7', assets='test', category='b', part_labels={'7': 'door'}))
                self.assertEqual(catalog.catalog_row('s/m/7', assets='test', category='a')['category'], 'a')
                load.reset_mock()
                with self.assertRaises(ValueError):
                    catalog.catalog_row('s/absent/7', assets='test')
                load.assert_not_called()
