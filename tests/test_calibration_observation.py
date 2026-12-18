import unittest
import numpy as np

from external_clients.calibration_regions import reusable_regions, meter_samples, meter_change
from external_clients.screenshot_privacy import mask_screenshot
from external_clients.garbage_observation import reconcile_observed_lock


class CalibrationObservationTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(client='jstris',screen_size=[100,100],
                           window_rect=[0,0,100,100],board=[5,5,20,40],
                           hold=[28,5,8,8],queue=[[40,5+i*12,8,8] for i in range(5)],
                           garbage_meter=[1,5,3,40],opponent_board=[65,5,20,40])

    def test_same_geometry_keeps_exact_coordinates(self):
        reusable = reusable_regions(self.config,self.config)
        self.assertEqual(reusable['board'],self.config['board'])
        self.assertEqual(reusable['queue4'],self.config['queue'][4])
        self.assertEqual(reusable['garbage_meter'],self.config['garbage_meter'])
        self.assertEqual(reusable['opponent_board'],self.config['opponent_board'])

    def test_moved_window_invalidates_old_coordinates(self):
        changed = {**self.config,'window_rect':[1,0,101,100]}
        self.assertEqual(reusable_regions(self.config,changed),{})

    def test_meter_reference_detects_visible_change(self):
        image=np.zeros((100,100,3),np.uint8)
        rect=self.config['garbage_meter']
        ref=meter_samples(image,rect)
        self.assertEqual(meter_change(image,rect,ref),0.)
        image[35:45,1:4]=[220,40,30]
        self.assertAlmostEqual(meter_change(image,rect,ref),.25)

    def test_optional_regions_masked_by_same_privacy_contract(self):
        image=np.full((100,100,3),200,np.uint8)
        masked=mask_screenshot(image,self.config)
        self.assertTrue(np.all(masked[5:45,1:4]==200))
        self.assertTrue(np.all(masked[5:45,65:85]==200))
        self.assertTrue(np.all(masked[90:,90:]==128))

    def test_observed_lock_clear_then_garbage(self):
        before=np.full((20,10),-1,dtype=np.int8)
        before[-1,:6]=2
        before[-2,0]=3
        placed=[(19,c) for c in range(6,10)]
        expected=np.full_like(before,-1)
        expected[-3,0]=3
        expected[-2:]=7
        expected[-2:,5]=-1
        self.assertEqual(reconcile_observed_lock(before,placed,0,expected),
                         dict(cleared_lines=1,inserted_rows=2,holes=(5,5)))
        expected[-4,8]=4
        self.assertIsNone(reconcile_observed_lock(before,placed,0,expected))


if __name__=='__main__':
    unittest.main()
