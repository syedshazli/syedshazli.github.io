---
title: Why More Flops is Better in Parallel Computing
author: Syed Shazli
pubDatetime: 2026-1-16T03:07:18Z
slug: flops
featured: true
draft: true
tags:
  - GPU
  - Parallelism
  - Hardware

description: An explanation of why higher flops is better in high performance computing, even if it may be unintuitive at first.
---

# Abstract
I'm in my second week of my Numerical Methods for Linear and Nonlinear Systems class at WPI. A recurring theme has been to design algorithms that scale, which is very interesting. One thing we discuss a lot is the amount of floating-point operations (FLOPs) algorithms incur.

Intuitively, more floating point operations should be a bad thing for your algorithms. It causes more steps in your algorithm, which can not only lead to scaling issues when you have vastly large inputs, but this can accumulate floating-point error as well, which can matter in accuracy sensitive environments. So why do performance engineers and ML engineers care so much about a high FLOP count, when in Numerical Methods, lower is better?

The reason comes down to how parallelism works. We're running algorithms we create at the speed of light, and it's happening across hundreds of cores.

Modern GPU's have already been designed to allow many FLOPs per second, so the bottleneck becomes memory access. ML workloads mostly have a large amount of data, most of which has to be stored in slower access memory than caches. Thus, the real bottleneck in ML workloads mostly ends up becoming optimizing memory movement.

Because we buy deep learning accelerators such as GPUs to increase throughput, it's natural to judge the worklods we run on them by their throughput, which is correlated to the FLOP count. As a result, for the most part, FLOP count is so important due to what is known as a roofline model.