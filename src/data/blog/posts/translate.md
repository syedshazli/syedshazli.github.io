---
title: An Interesting Note on Language Translation for Google
author: Syed Shazli
pubDatetime: 2026-12-22T03:07:18Z
slug: translate
featured: true
draft: false
tags:
  - GPUs
  - CPUs
  - Workloads
  - Hardware

description: A Note on Google and Language Translation
---
# Language Translation
This post could have been a tweet on my X (@Paralell_Shazli), but I'm on my laptop so might as well post it here. 

It's just interesting to think about how Google was a major player in the Computer Architecture and Deep Learning revolution. First off, coming out with Attention is All You Need, and then being the first major player to really lean in to Systolic Arrays to accelerate matmuls. However, the core reason Google pursued these ventures and made these innovations wasn't due to some ground-breaking invention such as LLM's, but rather to support a task that has been on Google.com for years: Language Translation! 

For starters, Jeff Dean, one of the masterminds at Google for basically helping carry their Distributed Systems and Deep Learning with Sanjay, realized in 2013 that if they did language translation on their CPU servers, they would have to double their data center footprint! 

As a result, this launched the birth of the TPU, where an ASIC was made specifically to offload the translation work onto a TPU rather than doubling the amount of CPUs in their fleet. The TPU had many novel things that birthed some great competition between Deep Learning Accelerators, the main one being systolic arrays, dedicated matrix multiplcation units meant to speed up matmuls, the most dense task in all of deep learning.

Then, they released Attention is All You Need since at the time, LSTMs and other RNNs weren't able to grasp long context translation tasks effectivley, and were not very paralell workloads, thereby starting the Deep Learning revolution. 

Now, it's quite interesting to think about how important language translation is to companies creating Deep Learning Accelerators. It's probably not in their biggest priorities, given we have Physical AI, Quantum Computing, LLMs, and other major scientific computing applications that get most of our attention. 

In fact, I beleive we can do mostly all of language translation on-chip, given current hardware capabilites. If this was the case 13 years ago, there wouldn't be a motivation or need to launch the TPU as a separate card at all. I feel like this just goes to show the innovations that arised even while Moore's Law was still active, and how the restrictions we had birthed the necessity of inventions such as dedicated systolic array units, which wasn't a new concept but rather something thought to be unnecessary before the demand for these tasks arose. The fact that workloads have drastically changed in the last 10 years may also suggest the hardware architecture's that exist today may motivate completeley new Deep Learning methods that are now sustainable, such as MAMBA.