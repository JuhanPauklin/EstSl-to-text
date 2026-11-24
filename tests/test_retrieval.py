import copy
import unittest
import numpy as np
from src.retrieval import pose_sequence, resample, nearest_neighbours, BODY_NAMES
from src.data import text_group

class RetrievalChecks(unittest.TestCase):
    def test_resampling_endpoints(self):
        x = np.array([[0.,2.],[2.,4.]])
        np.testing.assert_allclose(resample(x,3), [[0,2],[1,3],[2,4]])

    def test_nearest_known_candidate(self):
        i,d = nearest_neighbours([[9.,9.],[1.,1.]], [[0.,0.],[10.,10.]])
        np.testing.assert_array_equal(i,[1,0])
        np.testing.assert_allclose(d,[1,1])

    def test_translation_and_scale_invariance(self):
        rng=np.random.default_rng(3)
        data={'pose_names':np.array(BODY_NAMES), 'pose':rng.normal(size=(5,7,3)),
              'left_hand':rng.normal(size=(5,21,3)), 'right_hand':rng.normal(size=(5,21,3))}
        transformed=copy.deepcopy(data)
        for key in ['pose','left_hand','right_hand']:
            transformed[key]=data[key]*2.5 + np.array([3.,-2.,4.])
        np.testing.assert_allclose(pose_sequence(data),pose_sequence(transformed),atol=1e-6)

    def test_normalized_repeat(self):
        self.assertEqual(text_group(' Tere  ÕHTUST! '),text_group('tere õhtust!'))

if __name__=='__main__': unittest.main()
