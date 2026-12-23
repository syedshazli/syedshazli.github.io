---
title: Why More Flops is Better in Parallel Computing
author: Syed Shazli
pubDatetime: 2026-1-16T03:07:18Z
slug: flops
featured: true
draft: false
tags:
  - GPUs
  - Parallelism
  - Hardware
  - Deep Learning

description: An explanation of why higher flops is better in some applications of high performance computing, even if it may be unintuitive at first.
---

# Abstract
I'm in my second week of my Numerical Methods for Linear and Nonlinear Systems class at WPI. A recurring theme has been to design algorithms that scale, which is very interesting. One thing we discuss a lot is the amount of floating-point operations (FLOPs) algorithms incur.

Intuitively, more floating point operations should be a bad thing for your algorithms. It causes more steps in your algorithm, which can not only lead to scaling issues when you have vastly large inputs, but this can accumulate floating-point error as well, which can matter in accuracy sensitive environments. So why do performance engineers and ML engineers care so much about a high FLOP count, when in Numerical Methods, lower is better?

The reason comes down to how parallelism works. We're running algorithms we create at the speed of light, and it's happening across hundreds of cores.

Modern GPU's have already been designed to allow many FLOPs per second, so the bottleneck becomes memory access. ML workloads mostly have a large amount of data, most of which has to be stored in slower access memory than caches. Thus, the real bottleneck in ML workloads mostly ends up becoming optimizing memory movement.

Because we buy deep learning accelerators such as GPUs to increase throughput, it's natural to judge the worklods we run on them by their throughput, which is correlated to the FLOP count. However, there is a distinct difference between a FLOP count of an algorithm and FLOPS/second.

A total FLOPs count for an algorithm will help tell you how complex your algorithm is and how much work it requires. Since FLOP counts still account for bytes that need to be written back to memory, deep learning researchers actually do try and reduce the FLOP count! For example, FlashAttention attemps to not write intermediate weights to HBM, thereby reducing the FLOP count, and instead recomputing it on the fly. 

As total FLOPS measures the work needed, this is still different than FLOPS/second. FLOPS/second is more of a throughput measurement for your system, and as alluded to earlier, our Deep Learning Accelerators are designed to be throughput machines! AKA we want to get done with trillions of floating point operations per second in order to make paralellism worth it.

Deep Learning specifically adds FLOPs to algorithms to help go faster, contrary to the Numerical Methods thought. This is mostly due to how much we care about GPU utilization. If we finish responding to one prompt really fast, we are left with the GPU being idle and instead waiting to hear back from the slow main memory. So, to prevent our precious Deep Learning Accelerators from being idle, we might add more prompts to create calculations for before reaching out to main memory, such that we are keeping our GPUs constantly fed rather than idle.

# Summary
In this post, we learned about the nuance behind FLOP counts, as well as how FLOPS are used for a variety of things, from throughput metrics to GPU utilization. Stay tuned for a post on the roofline model, created by a PHD student of David Patterson!