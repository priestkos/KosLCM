"""Context window diagnostics should not echo host input."""

import unittest
from tempfile import TemporaryDirectory

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


class ContextLoggingTest(unittest.TestCase):
    def test_rejected_context_values_are_not_logged(self):
        with TemporaryDirectory() as home:
            engine = LCMEngine(config=LCMConfig(reserve_tokens_floor=100), hermes_home=home)
            try:
                with self.assertLogs('hermes_lcm.engine', level='DEBUG') as logs:
                    self.assertFalse(engine._set_context_length('invalid-marker', source='update_model'))
                    self.assertTrue(engine._set_context_length(' -01987 ', source='update_model'))
                    self.assertEqual(engine.context_length, 0)
                    engine._apply_session_start_metadata('fixture', {'context_length': 'session-marker'})
                    engine.context_length = 87
                    self.assertIsNone(engine._effective_assembly_token_cap())
                output = '\n'.join(logs.output)
                self.assertIn('ignored invalid', output)
                self.assertIn('cleared non-positive', output)
                self.assertIn('reserve_tokens_floor=100 disables reserve-based assembly cap', output)
                for value in ('invalid-marker', '01987', 'session-marker', 'context_length=87'):
                    with self.subTest(value=value):
                        self.assertNotIn(value, output)
            finally:
                engine.shutdown()
