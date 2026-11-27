"""V5.6.2: exact Windows timing crash and full-year virtual timestamps."""
import unittest
from pathlib import Path
import laboratory
import app

class LabTimingRepairTests(unittest.TestCase):
    def test_monotonic_deadline_already_elapsed_never_sleeps(self):
        observed=[]
        laboratory.wait_until_monotonic(10.0,should_stop=lambda:False,
                                         clock=lambda:10.000001,
                                         sleeper=observed.append)
        self.assertEqual(observed,[])

    def test_monotonic_deadline_overruns_between_iterations(self):
        # Recreates negative sleep: the first condition used to be true,
        # the next timer sample (just before time.sleep) exceeded deadline.
        readings=iter((9.9999,10.0001))
        observed=[]
        laboratory.wait_until_monotonic(10.0,should_stop=lambda:False,
                                         clock=lambda:next(readings),
                                         sleeper=observed.append)
        self.assertEqual(len(observed),1)
        self.assertGreater(observed[0],0)
        self.assertLessEqual(observed[0],.25)

    def test_zero_interval_does_not_sleep(self):
        readings=iter((100.5,))
        observed=[]
        laboratory.wait_until_monotonic(100.5,should_stop=lambda:False,
                                         clock=lambda:next(readings),
                                         sleeper=observed.append)
        self.assertEqual(observed,[])

    def test_wait_respects_stop(self):
        observed=[]
        laboratory.wait_until_monotonic(100.0,should_stop=lambda:True,
                                         clock=lambda:1.,
                                         sleeper=observed.append)
        self.assertEqual(observed,[])

    def test_ui_virtual_timestamp_has_year_and_utc(self):
        js=(Path(__file__).resolve().parents[1]/'static'/'dashboard.js').read_text(encoding='utf8')
        self.assertIn("year:'numeric'",js)
        self.assertIn("timeZone:'UTC'",js)
        self.assertIn("timeZoneName:'short'",js)
        self.assertIn("V1.0.0",js)

    def test_api_version_updated(self):
        self.assertEqual(app.app.version,'1.0.0')

if __name__=='__main__':unittest.main()
