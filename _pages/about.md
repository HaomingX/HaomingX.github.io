---
permalink: /
title: ""
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

## About Me

I am Haoming Xu (徐浩铭), a graduate student in the combined Master's and Ph.D. program in Artificial Intelligence at Zhejiang University, advised by Ningyu Zhang and Shumin Deng. I received my bachelor's degree in Computer Science and Technology from Harbin Institute of Technology in 2025.

My research focuses on **LLM Belief** and **Trustworthy Large Language Models** (大模型 Belief 和可信大模型). I study how language models maintain, update, and isolate beliefs across contexts, and how to diagnose and improve their truthfulness and consistency. My work also explores knowledge editing, machine unlearning, and hallucination mitigation.

I welcome collaborations on LLM belief and trustworthy AI. Please contact me at [haomingxu2003@gmail.com](mailto:haomingxu2003@gmail.com).

Outside of research, I am a big football fan, especially of **Manchester City** and **Pep Guardiola**. Always happy to connect with fellow football fans! ⚽

[View my Chinese CV]({{ '/cv/' | relative_url }}) · [Download PDF]({{ '/files/CV_cn.pdf' | relative_url }})

---

## 📝 Publications {#publications}

*You can find my publications on [Google Scholar](https://scholar.google.com.hk/citations?user=I_sHcmgAAAAJ&hl=zh-CN).*

<h3>First-Author Publications</h3>

<div class="publication-year">2026</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2605.30219" title="Figure 3 — BeliefTrack task environments and belief-management failure modes">
      <img src="{{ '/images/publications/cbm.webp' | relative_url }}" alt="BeliefTrack task environments and belief-management failure modes" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 3</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2605.30219">When Should Models Change Their Minds? Contextual Belief Management in LLMs</a></div>
      <div class="card-meta"><span>EMNLP 2026 Main</span></div>
      <div class="card-authors"><strong>Haoming Xu</strong>, Weihong Xu, Zongrui Li, Mengru Wang, Yunzhi Yao, Chiyu Wu, Jin Shang, Yu Gong, Shumin Deng</div>
      <div class="card-description">We introduce BeliefTrack to diagnose contextual belief management failures and study how belief-state rewards improve evidence-aligned belief revision.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2601.05905" title="Figure 2 — Illustration of high and low neighborhood consistency">
      <img src="{{ '/images/publications/ncb.webp' | relative_url }}" alt="Illustration of high and low neighborhood consistency" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 2</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2601.05905">Illusions of Confidence? Diagnosing LLM Truthfulness via Neighborhood Consistency</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://arxiv.org/abs/2601.05905" class="card-meta-icon" title="arXiv"><i class="fas fa-file-pdf"></i></a>
          <a href="https://github.com/zjunlp/belief" class="card-meta-icon" title="Code"><i class="fab fa-github"></i></a>
        </span>
        <span>ACL 2026 Main</span>
      </div>
      <div class="card-authors"><strong>Haoming Xu</strong>, Ningyuan Zhao, Yunzhi Yao, Weihong Xu, Hongru Wang, Xinle Deng, Shumin Deng, Jeff Z. Pan, Huajun Chen, Ningyu Zhang</div>
      <div class="card-description">We introduce Neighborhood Consistency Belief (NCB) to diagnose fragile beliefs in LLMs and study how to improve their robustness under contextual interference.</div>
    </div>
  </div>
</div>

<div class="publication-year">2025</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2503.21088" title="Figure 1 — Unlearning via model merging">
      <img src="{{ '/images/publications/semeval.webp' | relative_url }}" alt="Unlearning via model merging" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 1</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2503.21088">ZJUKLAB at SemEval-2025 Task 4: Unlearning via Model Merging</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://arxiv.org/abs/2503.21088" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
          <a href="https://github.com/zjunlp/unlearn/tree/main/semeval25" class="card-meta-icon" title="Code"><i class="fab fa-github"></i></a>
        </span>
        <span>ACL2025 Workshop - SemEval</span>
      </div>
      <div class="card-authors"><strong>Haoming Xu</strong>, Shuxun Wang, Yanqiu Zhao, Yi Zhong, Ziyan Jiang, Ningyuan Zhao, Shumin Deng, Huajun Chen, Ningyu Zhang</div>
      <div class="card-description">We propose a model-merging approach to machine unlearning that balances forgetting targeted knowledge with retaining unrelated capabilities.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2502.11190" title="Figure 3 — ReLearn data synthesis and unlearning framework">
      <img src="{{ '/images/publications/relearn.webp' | relative_url }}" alt="ReLearn data synthesis and unlearning framework" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 3</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2502.11190">Relearn: Unlearning via Learning for Large Language Models</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://arxiv.org/abs/2502.11190" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
          <a href="https://github.com/zjunlp/unlearn" class="card-meta-icon" title="Code"><i class="fab fa-github"></i></a>
        </span>
        <span>ACL2025 Main Poster</span>
      </div>
      <div class="card-authors"><strong>Haoming Xu</strong>, Ningyuan Zhao, Liming Yang, Sendong Zhao, Shumin Deng, Mengru Wang, Bryan Hooi, Nay Oo, Huajun Chen, Ningyu Zhang</div>
      <div class="card-description">We introduce ReLearn, a learning-based machine unlearning framework that uses synthesized data to promote targeted forgetting while preserving retained knowledge.</div>
    </div>
  </div>
</div>

<h3>Co-Authored Publications</h3>

<div class="publication-year">2026</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2510.18866" title="Figure 2 — LightMem architecture">
      <img src="{{ '/images/publications/lightmem.webp' | relative_url }}" alt="LightMem architecture" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 2</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2510.18866">LightMem: Lightweight and Efficient Memory-Augmented Generation</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://arxiv.org/abs/2510.18866" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
          <a href="https://github.com/zjunlp/LightMem" class="card-meta-icon" title="Code"><i class="fab fa-github"></i></a>
        </span>
        <span>ICLR 2026</span>
      </div>
      <div class="card-authors">Jizhan Fang, Xinle Deng, <strong>Haoming Xu</strong>, Ziyan Jiang, Yuqi Tang, Ziwen Xu, Shumin Deng, Yunzhi Yao, Mengru Wang, Shuofei Qiao, Huajun Chen, Ningyu Zhang</div>
      <div class="card-description">A lightweight and efficient memory-augmented generation framework for large language models.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://www.nature.com/articles/s42256-026-01276-y" title="Figure 1 — Knowledge editing techniques and research directions">
      <img src="{{ '/images/publications/nmi.webp' | relative_url }}" alt="Knowledge editing techniques and research directions" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 1</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://www.nature.com/articles/s42256-026-01276-y">Towards Principled Knowledge Editing Methods for Large Language Model Reasoning</a></div>
      <div class="card-meta"><span>Nature Machine Intelligence (NMI), 2026</span></div>
      <div class="card-authors">Ningyu Zhang, Yunzhi Yao, Jiaxin Qin, <strong>Haoming Xu</strong>, Yuqi Zhu, Zeping Yu, Mengru Wang, Yuqi Tang, Jia-Chen Gu, Shumin Deng, Huajun Chen</div>
      <div class="card-description">A systematic analysis of the challenges and limitations of knowledge editing for reasoning models, with directions for principled methods that address reasoning capabilities.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2610.20399" title="Figure 2 — Cortex rehearsal and consolidation workflow">
      <img src="{{ '/images/publications/cortex.webp' | relative_url }}" alt="Cortex rehearsal and consolidation workflow" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 2</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2610.20399">Cortex: Consolidating Context into Parametric Memory</a></div>
      <div class="card-meta"><span>arXiv 2026</span></div>
      <div class="card-authors">Jintian Zhang, Feng He, Xinnian Liang, Ziwen Xu, <strong>Haoming Xu</strong>, Haojing Huang, Shuangzhi Wu, Ningyu Zhang</div>
      <div class="card-description">Consolidates context-dependent capabilities into model parameters while retaining unrelated capabilities.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2608.20202" title="Figure 2 — MemTrapBench construction pipeline">
      <img src="{{ '/images/publications/memtrap.webp' | relative_url }}" alt="MemTrapBench construction pipeline" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 2</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2608.20202">MemTrapBench: Benchmarking Cognitive Traps in LLM Memory Use</a></div>
      <div class="card-meta"><span>arXiv 2026</span></div>
      <div class="card-authors">Mengru Wang, Haozhe Luo, Zhenqian Xu, Zhixiang Cui, <strong>Haoming Xu</strong>, Qu Yang, Jizhan Fang, Junfeng Fang, Ningyu Zhang</div>
      <div class="card-description">Evaluates how retrieved memories can distort reasoning and beliefs.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2608.12036" title="Figure 1 — Comparison of Mechanist and existing AI scientists">
      <img src="{{ '/images/publications/mechanist.webp' | relative_url }}" alt="Comparison of Mechanist and existing AI scientists" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 1</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2608.12036">Mechanist: AI as a Scientific Instrument for Discovering the Mechanisms of Intelligence</a></div>
      <div class="card-meta"><span>arXiv 2026</span></div>
      <div class="card-authors">Mengru Wang, Junfeng Fang, Shuofei Qiao, Zhenqian Xu, <strong>Haoming Xu</strong>, Haoxiong Wang, Shumin Deng, Linyi Yang, Xin Xu, Yunzhi Yao, Dan Zhang, Fei Shen, Zhixiang Cui, Buqiang Xu, Haozhe Luo, Yunxiang Wei, Ningyu Zhang, Julian McAuley, Tat Seng Chua, Huajun Chen</div>
      <div class="card-description">An agentic research system for investigating mechanisms underlying AI intelligence.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://aclanthology.org/2026.emnlp-main.584/" title="Figure 1 — Evolving analytical states in LongDS">
      <img src="{{ '/images/publications/longds.webp' | relative_url }}" alt="Evolving analytical states in LongDS" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 1</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://aclanthology.org/2026.emnlp-main.584/">LongDS-Bench: On the Failure of Long-Horizon Agentic Data Analysis</a></div>
      <div class="card-meta"><span>EMNLP 2026 Main</span></div>
      <div class="card-authors">Kewei Xu, Xiaoben Lu, Shuofei Qiao, Zihan Ding, <strong>Haoming Xu</strong>, Lei Liang, Ningyu Zhang</div>
      <div class="card-description">Evaluates agents’ ability to maintain and update analytical states across long data-analysis tasks.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://aclanthology.org/2026.acl-long.1443/" title="Figure 1 — Levels of behavioral controllability">
      <img src="{{ '/images/publications/controllable.webp' | relative_url }}" alt="Levels of behavioral controllability" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 1</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://aclanthology.org/2026.acl-long.1443/">How Controllable Are Large Language Models? A Unified Evaluation across Behavioral Granularities</a></div>
      <div class="card-meta"><span>ACL 2026 Main</span></div>
      <div class="card-authors">Ziwen Xu, Kewei Xu, <strong>Haoming Xu</strong>, Haiwen Hong, Longtao Huang, Hui Xue, Ningyu Zhang, Yongliang Shen, Guozhou Zheng, Huajun Chen, Shumin Deng</div>
      <div class="card-description">A hierarchical evaluation of LLM controllability across language features, sentiment, and personality.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://openreview.net/forum?id=w5I11HrMgJ" title="Concept illustration — Concept illustration of long-horizon mobile memory">
      <img src="{{ '/images/publications/mobilemem.svg' | relative_url }}" alt="Concept illustration of long-horizon mobile memory" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Concept illustration</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://openreview.net/forum?id=w5I11HrMgJ">MobileMem: Evaluating Long-Horizon Memory for Language Agents in Real-World Mobile Environments</a></div>
      <div class="card-meta"><span>ICLR 2026 Workshop on Lifelong Agents</span></div>
      <div class="card-authors">Xinle Deng, Yida Xue, Yijun Chen, Mingjun Mao, Ruobin Zhong, Buqiang Xu, Jizhan Fang, <strong>Haoming Xu</strong>, Tingwei Wu, Yajing Xu, Shumin Deng, Haofen Wang, Huajun Chen, Ningyu Zhang</div>
      <div class="card-description">A benchmark for long-horizon agent memory grounded in mobile user experiences.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2603.04448" title="Figure 2 — SkillNet skill creation and filtering pipeline">
      <img src="{{ '/images/publications/skillnet.webp' | relative_url }}" alt="SkillNet skill creation and filtering pipeline" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 2</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2603.04448">SkillNet: Create, Evaluate, and Connect AI Skills</a></div>
      <div class="card-meta"><span>arXiv 2026</span></div>
      <div class="card-authors">Yuan Liang, Ruobin Zhong, <strong>Haoming Xu</strong>, Chen Jiang, Yi Zhong, Runnan Fang, Jia-Chen Gu, Shumin Deng, Yunzhi Yao, Mengru Wang, Shuofei Qiao, Xin Xu, Tongtong Wu, Kun Wang, Yang Liu, Zhen Bi, Jungang Lou, Yuchen Eleanor Jiang, Hangcheng Zhu, Gang Yu, Haiwen Hong, Longtao Huang, Hui Xue, Chenxi Wang, Yijun Wang, Zifei Shan, Xi Chen, Zhaopeng Tu, Feiyu Xiong, Xin Xie, Peng Zhang, Zhengke Gui, Lei Liang, Jun Zhou, Chiyu Wu, Jin Shang, Yu Gong, Junyu Lin, Changliang Xu, Hongjie Deng, Wen Zhang, Keyan Ding, Qiang Zhang, Fei Huang, Ningyu Zhang, Jeff Z. Pan, Guilin Qi, Haofen Wang, Huajun Chen</div>
      <div class="card-description">An open infrastructure for organizing, evaluating, and reusing AI agent skills.</div>
    </div>
  </div>
</div>

<div class="publication-year">2025</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2410.11779" title="Figure 4 — DeCo dynamic correction decoding framework">
      <img src="{{ '/images/publications/deco.webp' | relative_url }}" alt="DeCo dynamic correction decoding framework" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 4</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2410.11779">MLLM Can See? Dynamic Correction Decoding for Hallucination Mitigation</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://arxiv.org/abs/2410.11779" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
          <a href="https://github.com/zjunlp/DeCo" class="card-meta-icon" title="Code"><i class="fab fa-github"></i></a>
        </span>
        <span>ICLR 2025 Poster</span>
      </div>
      <div class="card-authors">Chenxi Wang, Xiang Chen, Ningyu Zhang, Bozhong Tian, <strong>Haoming Xu</strong>, Shumin Deng, Huajun Chen</div>
      <div class="card-description">A dynamic correction decoding strategy for multimodal large language models to mitigate hallucinations.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://doi.org/10.36227/techrxiv.176240454.46531513/v1" title="Concept illustration — Concept illustration of reasoning-aware knowledge editing">
      <img src="{{ '/images/publications/rethinking.svg' | relative_url }}" alt="Concept illustration of reasoning-aware knowledge editing" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Concept illustration</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://doi.org/10.36227/techrxiv.176240454.46531513/v1">Rethinking Knowledge Editing in Reasoning Era</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://doi.org/10.36227/techrxiv.176240454.46531513/v1" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
        </span>
        <span>Authorea 2025</span>
      </div>
      <div class="card-authors">Yunzhi Yao, Jiaxin Qin, Ningyu Zhang, <strong>Haoming Xu</strong>, Yuqi Zhu, Zeping Yu, Mengru Wang, Yuqi Tang, Jia-Chen Gu, Shumin Deng, Nanyun Peng, Huajun Chen</div>
      <div class="card-description">Revisiting knowledge editing methods for large language models in the reasoning era.</div>
    </div>
  </div>
</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2504.15133" title="Figure 3 — EasyEdit2 architecture">
      <img src="{{ '/images/publications/easyedit2.webp' | relative_url }}" alt="EasyEdit2 architecture" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 3</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2504.15133">EasyEdit2: An Easy-to-use Steering Framework for Editing Large Language Models</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://arxiv.org/abs/2504.15133" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
          <a href="https://github.com/zjunlp/EasyEdit" class="card-meta-icon" title="Code"><i class="fab fa-github"></i></a>
        </span>
        <span>EMNLP 2025 Demo Track</span>
      </div>
      <div class="card-authors">Ziwen Xu, Shuxun Wang, Kewei Xu, <strong>Haoming Xu</strong>, Mengru Wang, Xinle Deng, Yunzhi Yao, Guozhou Zheng, Huajun Chen, Ningyu Zhang</div>
      <div class="card-description">An easy-to-use steering framework for editing large language models with improved performance.</div>
    </div>
  </div>
</div>

<div class="publication-year">2024</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://ieeexplore.ieee.org/document/10599305" title="Concept illustration — Concept illustration of CMCOQA evaluation dimensions">
      <img src="{{ '/images/publications/cmcoqa.svg' | relative_url }}" alt="Concept illustration of CMCOQA evaluation dimensions" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Concept illustration</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://ieeexplore.ieee.org/document/10599305">CMCOQA: A Chinese Medical Complex Open-Question Answering Benchmark</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://ieeexplore.ieee.org/document/10599305" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
        </span>
        <span>BIBM 2024</span>
      </div>
      <div class="card-authors"><strong>Zijian Li</strong>, Sendong Zhao, Haochun Wang, <strong>Haoming Xu</strong>, Bing Qin, Ting Liu</div>
      <div class="card-description">A comprehensive benchmark for Chinese medical complex open-question answering systems.</div>
    </div>
  </div>
</div>

<div class="publication-year">2023</div>

<div class="publication-card">
  <div class="card-content">
    <a class="publication-figure" href="https://arxiv.org/abs/2309.04175" title="Figure 2 — Knowledge-based response generation process">
      <img src="{{ '/images/publications/medical.webp' | relative_url }}" alt="Knowledge-based response generation process" loading="lazy" decoding="async" />
      <span class="publication-figure-caption">Figure 2</span>
    </a>
    <div class="card-body">
      <div class="card-title"><a href="https://arxiv.org/abs/2309.04175">Knowledge-Tuning Large Language Models with Structured Medical Knowledge Bases for Reliable Response Generation in Chinese</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://arxiv.org/abs/2309.04175" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
        </span>
        <span>arXiv 2023</span>
      </div>
      <div class="card-authors">Haochun Wang, Sendong Zhao, Zewen Qiang, Zijian Li, Nuwa Xi, Yanrui Du, MuZhen Cai, Haoqiang Guo, Yuhan Chen, <strong>Haoming Xu</strong>, Bing Qin, Ting Liu</div>
      <div class="card-description">Integrating structured medical knowledge bases to improve reliable response generation in Chinese medical QA systems.</div>
    </div>
  </div>
</div>

---

## 🚀 Projects {#projects}

<div class="project-card">
  <div class="card-content">
    <div class="card-body">
      <div class="card-title"><a href="https://github.com/zjunlp/EasyEdit/blob/main/README_2.md">EasyEdit2: An Easy-to-use Steering Framework for Editing Large Language Models</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://github.com/zjunlp/EasyEdit/blob/main/README_2.md" class="card-meta-icon" title="GitHub"><i class="fab fa-github"></i></a>
        </span>
      </div>
      <div class="card-description">An easy-to-use steering framework for large language models with improved editing capabilities and user experience.</div>
    </div>
  </div>
</div>

<div class="project-card">
  <div class="card-content">
    <div class="card-body">
      <div class="card-title"><a href="https://github.com/zjunlp/EasyEdit">EasyEdit: An Easy-to-use Knowledge Editing Framework for LLMs</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://github.com/zjunlp/EasyEdit" class="card-meta-icon" title="GitHub"><i class="fab fa-github"></i></a>
        </span>
      </div>
      <div class="card-description">As a core maintainer, I integrated DPO and QLoRA alignment and fine-tuning modules, contributed to the framework architecture, and optimized MEMIT and ROME for performance and extensibility across model architectures.</div>
    </div>
  </div>
</div>

<div class="project-card">
  <div class="card-content">
    <div class="card-body">
      <div class="card-title"><a href="https://github.com/zjunlp/LightMem">LightMem: Lightweight and Efficient Memory-Augmented Generation</a></div>
      <div class="card-meta">
        <span class="card-meta-icons">
          <a href="https://github.com/zjunlp/LightMem" class="card-meta-icon" title="GitHub"><i class="fab fa-github"></i></a>
          <a href="https://arxiv.org/abs/2510.18866" class="card-meta-icon" title="Paper"><i class="fas fa-file-pdf"></i></a>
        </span>
      </div>
      <div class="card-description">An ICLR 2026 project for efficient long-term memory management and reduced redundancy in long-context scenarios. I contributed to Memory repository baselines and ongoing maintenance.</div>
    </div>
  </div>
</div>

---

## 📖 Education {#education}

**Artificial Intelligence · Combined Master's and Ph.D. Program**<br>
Zhejiang University, September 2025 - June 2030 (expected)<br>
Advisors: Ningyu Zhang and Shumin Deng

**Bachelor of Computer Science and Technology**<br>
School of Honors, Harbin Institute of Technology, September 2021 - June 2025

---

## 🏆 Honors & Competitions {#honors}

- **Second place**, SemEval-2025 Task 4: LLM Unlearning. Led the team in combining unlearning methods and model merging to balance forgetting and retention.
- **Global Second Prize**, ASC24 Student Supercomputer Challenge. Optimized LLM inference with vLLM, quantization, and early stopping to improve throughput in a supercomputing environment.
- **Jiang Chen Scholarship** and **Zhejiang Provincial Xinmiao Talent Program**.

---

## 💻 Internship Experience {#internships}

- **Algorithm Intern** | *June 2026 - present*<br>
  Alibaba Security AGI Lab · Yuvion Team, China
- **Research Intern** | *July 2023 - June 2024*<br>
  Research Center for [Social Computing and Interactive Robotics (SCIR)](https://ir.hit.edu.cn/), Harbin Institute of Technology, Harbin, China
- **AI Technology Intern** | *July 2022 - August 2022*<br>
  LEJU Robotics, Suzhou, China
