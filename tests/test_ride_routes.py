import unittest

import torch

from model.pmnet_lrra import _ConvBnReLUwithLRRA


class RideRouteMaskTest(unittest.TestCase):
    def test_domain_specific_site_masks(self):
        masks = {"USC": [], "UCLA": ["probe"], "Boston": ["other"]}
        layer = _ConvBnReLUwithLRRA(
            2,
            3,
            1,
            1,
            0,
            1,
            ["USC", "UCLA", "Boston"],
            use_bnra=False,
            lrra_name="probe",
            active_modules=masks,
            adapter_type_by_task={"UCLA": "nlrra", "Boston": "lrra"},
            use_film=True,
            film_active_modules=masks,
        )

        self.assertTrue(layer.use_lrra)
        self.assertTrue(layer.use_film)
        self.assertEqual(layer.adapter["UCLA"].__class__.__name__, "_ChannelAdapter")
        self.assertEqual(layer.adapter["Boston"].__class__.__name__, "_LRRA")

        inputs = torch.randn(1, 2, 4, 4)
        for task in masks:
            output, returned_task = layer((inputs, task))
            self.assertEqual(output.shape, (1, 3, 4, 4))
            self.assertEqual(returned_task, task)


if __name__ == "__main__":
    unittest.main()
