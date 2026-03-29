#!/usr/bin/env python3
"""Collection of gradient descent optimizers."""
import sys, math

class SGD:
    def __init__(self, lr=0.01, momentum=0.0):
        self.lr, self.momentum = lr, momentum; self.v = None
    def step(self, params, grads):
        if self.v is None: self.v = [0]*len(params)
        for i in range(len(params)):
            self.v[i] = self.momentum*self.v[i] + grads[i]
            params[i] -= self.lr*self.v[i]

class AdaGrad:
    def __init__(self, lr=0.01, eps=1e-8):
        self.lr, self.eps = lr, eps; self.G = None
    def step(self, params, grads):
        if self.G is None: self.G = [0]*len(params)
        for i in range(len(params)):
            self.G[i] += grads[i]**2
            params[i] -= self.lr*grads[i]/(math.sqrt(self.G[i])+self.eps)

class RMSProp:
    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        self.lr, self.beta, self.eps = lr, beta, eps; self.v = None
    def step(self, params, grads):
        if self.v is None: self.v = [0]*len(params)
        for i in range(len(params)):
            self.v[i] = self.beta*self.v[i]+(1-self.beta)*grads[i]**2
            params[i] -= self.lr*grads[i]/(math.sqrt(self.v[i])+self.eps)

class Adam:
    def __init__(self, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps; self.m = self.v = None; self.t = 0
    def step(self, params, grads):
        self.t += 1
        if self.m is None: self.m = [0]*len(params); self.v = [0]*len(params)
        for i in range(len(params)):
            self.m[i] = self.b1*self.m[i]+(1-self.b1)*grads[i]
            self.v[i] = self.b2*self.v[i]+(1-self.b2)*grads[i]**2
            mh = self.m[i]/(1-self.b1**self.t); vh = self.v[i]/(1-self.b2**self.t)
            params[i] -= self.lr*mh/(math.sqrt(vh)+self.eps)

def main():
    def f(x,y): return (x-3)**2+(y-7)**2
    def grad(x,y): return [2*(x-3), 2*(y-7)]
    for name, opt in [("SGD",SGD(0.1,0.9)),("AdaGrad",AdaGrad(1.0)),("RMSProp",RMSProp(0.1)),("Adam",Adam(0.5))]:
        p = [0.0, 0.0]
        for _ in range(100): g = grad(*p); opt.step(p, g)
        print(f"  {name:8s}: ({p[0]:.4f}, {p[1]:.4f}) f={f(*p):.6f}")

if __name__ == "__main__": main()
