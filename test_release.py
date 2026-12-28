import unittest

import audit


class AuditTests(unittest.TestCase):
    def test_snapshot(self):
        audit.check(audit.load())

    def test_duplicate(self):
        rows = audit.load()
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            audit.check(rows)

    def test_wrong_subset(self):
        rows = audit.load()
        rows[1]['reachable'] = '1'
        with self.assertRaises(ValueError):
            audit.check(rows)

    def test_flipped_score(self):
        rows = audit.load()
        rows[0]['pruned_wsp'] = '0'
        with self.assertRaises(ValueError):
            audit.check(rows)


class GraftTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        self.z = torch.zeros(8, 128)
        self.prompt = torch.tensor([[-1.], [-2.]])
        self.banks = dict(cue=torch.tensor([[99.]]), stop=torch.tensor([[98.]]))
        for name, start, count in [('headers', 0, 3), ('body', 3, 9), ('x', 12, 20),
                                   ('y', 32, 20), ('first', 52, 4), ('next', 56, 4)]:
            self.banks[name] = torch.arange(start, start+count).float().view(-1, 1, 1)

    def spans(self, expected):
        from grafts import wsp_v4
        out = wsp_v4(self.prompt, self.z, self.banks, tail=1)
        self.assertEqual(out.flatten().tolist(), [-1, 99, *expected, -2])

    def test_route_and_features(self):
        from grafts import features
        self.z[0, 99] = self.z[0, 108] = self.z[2, 98] = self.z[2, 106] = 1
        self.spans([1, 53, 58, 98])
        self.assertEqual(features(self.z).tolist(), [0, 1, 0, 0, 0, 1, 0, 1])
        self.z[0, 108] = -1
        self.spans([1, 3])
        self.assertEqual(features(self.z).tolist(), [0, 0, 0, 0, 1, 1, 0, 1])

    def test_endpoint(self):
        self.z[0, 98] = self.z[2, 104] = self.z[3, 109] = 1
        self.spans([2, 20, 45])

    def test_exits(self):
        self.z[0, 96] = self.z[7, 101] = 1
        self.spans([0, 9])

    def test_compass(self):
        from grafts import Compass, pre_layer
        model = Compass().bfloat16()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 53483)
        deltas = model(self.t.ones(2, 8))
        self.assertEqual(list(deltas), [17, 19, 23])
        h = self.t.ones(2, 3, 6656)
        for layer in range(24):
            h = pre_layer(h, layer, deltas)
        self.assertEqual(tuple(h.shape), (2, 7, 6656))
        self.t.testing.assert_close(h[:, :4], sum(v.float() for v in deltas.values()))
        self.assertTrue((h[:, 4:] == 1).all())
