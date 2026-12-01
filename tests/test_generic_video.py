"""Different object geometries and image sequences exercise the common path."""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from ego_sim.instance_prompts import views_from_prompts


class GenericVideoTests(unittest.TestCase):

    def test_instance_prompts_have_no_box_or_fixed_person_count(self):
        views=views_from_prompts({'views':[{'instances':[
            {'id':'mug','points':[[10,15]],'labels':[1]},
            {'id':'tool','box':[20,30,50,60]},
            {'id':'person','absent':True}]}]},1)
        self.assertEqual(len(views[0]['instances']),3)
        legacy=views_from_prompts({'box_top':[[[0,0],[10,0],[10,10],[0,10]]],
                                  'body_points':[[1,2],[3,4],[5,6],[7,8]]},1)
        self.assertEqual(legacy[0]['instances'][1]['labels'],[1,1,1,1,0])



if __name__=='__main__':unittest.main()
