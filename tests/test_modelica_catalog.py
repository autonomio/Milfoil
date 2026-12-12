import json
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
import unittest

from formalgen.equation_catalog import check_equation, lookup


EXAMPLES = Path(__file__).parents[1] / 'examples/equations'
STANDARD = 'modelica-standard-library/'
BUILDINGS = 'modelica-buildings/'


class ModelicaCatalogTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('z3'), 'z3-solver is not installed')
    def test_exact_bounds_for_mechanical_electrical_and_thermal_relations(self):
        fixtures = (
            ('translational-spring-force', {'c': [100, 100], 's_rel': ['0.32', '0.35'],
                                            's_rel0': ['0.30', '0.30']}, [2, 5]),
            ('translational-damper-force', {'d': [3, 3], 'v_rel': [-2, 4]}, [-6, 12]),
            ('translational-mass-acceleration', {'m': [4, 4], 'f_a': [1, 5], 'f_b': [1, 3]}, ['0.5', 2]),
            ('resistor-voltage', {'R': [10, 10], 'alpha': ['0.004', '0.004'], 'T_heatPort': [300, 300],
                                  'T_ref': [290, 290], 'i': [1, 2]}, ['10.4', '20.8']),
            ('capacitor-current', {'C': ['0.001', '0.001'], 'dv_dt': [-2, 3]}, ['-0.002', '0.003']),
            ('inductor-voltage', {'L': [2, 2], 'di_dt': [-2, 4]}, [-4, 8]),
            ('heat-capacitor-heat-flow', {'C': [100, 100], 'dT_dt': [-2, 3]}, [-200, 300]),
        )
        for name, box, target in fixtures:
            with self.subTest(equation=name):
                self.assert_supported(STANDARD + name, {'bounds': box, 'target': target})

    @unittest.skipUnless(find_spec('z3'), 'z3-solver is not installed')
    def test_packaged_heat_flow_examples_and_source_licenses(self):
        examples = (
            (STANDARD + 'thermal-conductor-heat-flow', 'modelica-heat-flow.json', 'BSD-3-Clause'),
            (BUILDINGS + 'interior-fixed-convection-heat-flow', 'buildings-convection.json', 'Modified 3-clause BSD'),
        )
        for identifier, fixture, license_name in examples:
            with self.subTest(equation=identifier):
                record = self.assert_supported(identifier, json.loads((EXAMPLES / fixture).read_text()))
                source = record['source']
                self.assertEqual(source['license'], license_name)
                self.assertTrue(files('formalgen').joinpath('data/equations', source['license_file']).is_file())
                self.assertGreater(len(source['relations']), 1)
                self.assertTrue(all(item['line'] > 0 and item['path'].endswith('.mo') for item in source['relations']))
                self.assertEqual(record['output']['unit'], 'W')

    def assert_supported(self, identifier, fixture):
        record = lookup(identifier)
        result = check_equation(record, **fixture)
        self.assertEqual([item['status'] for item in result['checks']], ['supported'] * 3)
        self.assertEqual(result['checks'][0]['details']['enclosure'], result['target'])
        return record


if __name__ == '__main__':
    unittest.main()
