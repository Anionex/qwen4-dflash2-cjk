"""Small complete-enumeration checks for the coupled verification objective."""
from itertools import product
import unittest

import torch
from verify_cost import WindowSampler, costs, expected_calls


class VerifyCostTest(unittest.TestCase):
    def test_window_sampler(self):
        a, b = WindowSampler(81), WindowSampler(81)
        for n in (2, 8, 17, 113):
            for _ in range(15):
                q = a.draw('x', 9, n, 16)
                self.assertEqual(q, b.draw('x', 9, n, 16))
                self.assertEqual(q, list(range(q[0], q[0]+min(n-1, 16))))
                self.assertGreaterEqual(q[0], 9)
                self.assertLess(q[-1], 9+n-1)

    def test_extremes_and_padding(self):
        u = torch.zeros(3, 17, 7, dtype=torch.double)
        u[1:] = 1
        keep = torch.ones(3, 17, dtype=torch.bool)
        keep[2, 8:] = False
        self.assertEqual(expected_calls(u, keep).tolist(), [17., 3., 1.])

    def test_enumeration_and_gradient(self):
        x = torch.tensor([[[.2,.4],[.3,.8],[.5,.6],[.9,.3]]], dtype=torch.double, requires_grad=True)
        keep = torch.ones((1,4), dtype=torch.bool)
        brute = 0.
        for bits in product([0,1], repeat=8):
            pos, count = 0, 0
            while pos < 4:
                count += 1
                n = bits[pos*2] * (1 + bits[pos*2+1])
                pos += n + 1
            p = torch.where(torch.tensor(bits, dtype=torch.bool), x.flatten(), 1-x.flatten())
            brute = brute + count*p.prod()
        got = expected_calls(x, keep).sum()
        torch.testing.assert_close(got, brute, atol=1e-12, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(got,x)[0], torch.autograd.grad(brute,x)[0],
                                   atol=1e-12, rtol=0)
        self.assertTrue(torch.autograd.gradcheck(lambda p:expected_calls(p,keep), (x,)))

    def test_absent_token_and_known_slot(self):
        score = torch.zeros(3,3,2,requires_grad=True)
        ids = torch.tensor([[[5,6],[1,2],[3,4]]]).expand_as(score)
        labels = torch.tensor([[5,1,4],[5,9,3],[5,2,3]])
        keep = torch.ones(1,3,dtype=torch.bool)
        slots = torch.tensor([False,True,True])
        result = costs(score,ids,labels,torch.ones_like(labels),slots,keep)
        expected = expected_calls(torch.tensor([[[.5,.5],[0.,.5],[.5,.5]]]),keep)/3
        torch.testing.assert_close(result,expected)
        result.sum().backward()
        self.assertTrue(torch.isfinite(score.grad).all())
        self.assertEqual(float(score.grad[:,0].abs().max()),0.)
        self.assertEqual(float(score.grad[1].abs().max()),0.)

if __name__=='__main__':unittest.main()
