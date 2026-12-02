# Multi-Paradigm Collaborative Adversarial Attack Against Multi-Modal Large Language Models

**Authors:** Yuanbo Li, Tianyang Xu, Cong Hu, Tao Zhou, Xiao-Jun Wu, Josef Kittler

**Original paper:** arXiv:2603.04846v3 · https://arxiv.org/abs/2603.04846


> **Chú thích chuyển đổi:** Văn bản giữ nguyên tiếng Anh. Các hình, bảng lớn và thuật toán được chèn dưới dạng ảnh cắt trực tiếp từ PDF để tránh sai lệch định dạng. Một số công thức toán học được giữ ở dạng trích xuất gần đúng; đối chiếu PDF gốc khi cần ký hiệu chính xác.


<!-- Source PDF: page 1/17 -->


1School of Artificial Intelligence and Computer Science, Jiangnan University


2Centre for Vision, Speech and Signal Processing (CVSSP), University of Surrey


liyuanbo12138@163.com, {tianyang.xu, conghu, taozhou.ai, wu xiaojun}@jiangnan.edu.cn


j.kittler@surrey.ac.uk


## Abstract


The rapid progress of Multi-Modal Large Language Models (MLLMs) has significantly advanced downstream applications. However, this progress also exposes serious transferable adversarial vulnerabilities. In general, existing adversarial attacks against MLLMs typically rely on surrogate models trained within a single learning paradigm and perform independent optimisation in their respective feature spaces. This straightforward setting naturally restricts the richness of feature representations, delivering limits on the search space and thus impeding the diversity of adversarial perturbations. To address this, we propose a novel Multi-Paradigm Collaborative Attack (MPCAttack) framework to boost the transferability of adversarial examples against MLLMs. In principle, MPCAttack aggregates semantic representations, from both visual images and language texts, to facilitate joint adversarial optimisation on the aggregated features through a Multi-Paradigm Collaborative Optimisation (MPCO) strategy. By performing contrastive matching on multi-paradigm features, MPCO adaptively balances the importance of different paradigm representations and guides the global perturbation optimisation, effectively alleviating the representation bias. Extensive experimental results on multiple benchmarks demonstrate the superiority of MPCAttack, indicating that our solution consistently outperforms state-of-the-art methods in both targeted and untargeted attacks on open-source and closed-source MLLMs. The code is released at https: //github.com/LiYuanBoJNU/MPCAttack.


## 1. Introduction


The rapid advancement of multi-modal large language models (MLLMs) [1, 2, 45, 52] has substantially enhanced the capability of artificial intelligence systems to achieve


*Corresponding Author


![Figure 1 — MPCAttack vs. single-paradigm approaches and attack performance](MPCAttack_assets/page_01_visual_01.png)

*Figure 1 — MPCAttack vs. single-paradigm approaches and attack performance (PDF, tr. 1).*


joint understanding and reasoning across visual and textual modalities. However, as MLLMs have received wide attention in safety-critical domains, growing concerns have emerged regarding their robustness and security. Recent


<!-- Source PDF: page 2/17 -->


studies indicate that MLLMs, similar to unimodal vision or language models, are highly vulnerable to adversarial attacks [11, 26, 39, 49, 51]. By introducing well-designed perturbations into visual inputs, adversaries can manipulate the model’s perception and reasoning processes, leading to incorrect or misleading textual responses. These vulnerabilities expose fundamental weaknesses in multi-modal feature representations and highlight the pressing need for powerful adversarial attack frameworks to rigorously assess the security of MLLMs.


Existing studies have proposed various adversarial attack frameworks against MLLMs to investigate their vulnerabilities, with a major concern being raised against transferable adversarial attacks [5, 18, 23, 50]. Particularly, these attacks leverage adversarial examples generated from white-box surrogate models to mislead black-box target models. However, existing transferable attacks [25, 29, 48] against MLLMs typically rely on surrogate models trained under a single learning paradigm, such as cross-modal alignment (e.g., CLIP [37]), to craft adversarial examples. Although these transferable attacks promote progress in the construction of transferable adversarial examples, two critical issues remain to be addressed. (1) Single-paradigm representation constraint. Optimising adversarial perturbations within a single learning paradigm confines to a limited feature space, thus leading to reduced diversity and poor generalisation. The underlying reason lies in the fact that each paradigm captures only part of the multi-modal semantics. For instance, the cross-modal alignment paradigm [37] focuses on modality matching, the multi-modal understanding paradigm [34] captures abstract semantic relations, and the visual self-supervised paradigm [34] emphasises low-level visual cues. As a result, perturbations generated from a single paradigm often overfit its own representational bias, which performs ineffective transferability across different MLLMs. (2) Independent feature optimisation without collaboration. Existing attempts typically treat features from different surrogate models as independent optimisation objectives, with simple fusion strategies being used for final aggregation. This independent optimisation strategy overlooks the potential semantic complementarity between different representation spaces, thereby constraining the optimisation process within each local feature space, thus limiting its ability to capture global semantic relationships. The lack of coordination among features can lead to redundant gradient directions, causing the perturbation optimisation to fall into local optima and consequently weakening the transferability of the generated adversarial examples.


Drawing on this, we propose a novel Multi-Paradigm Collaborative Adversarial Attack framework (MPCAttack) that enhances the transferability of adversarial examples across MLLMs. MPCAttack fully integrates multi-ple large-scale learning paradigms, such as cross-modal


alignment, multi-modal understanding, and visual self-supervised learning, to construct more comprehensive visual and semantic feature representations. Through a Multi-Paradigm Collaborative Optimisation (MPCO) strategy, MPCAttack performs contrastive matching optimisation on aggregated features and adaptively emphasises the most informative regions within each paradigm. This collaborative mechanism effectively alleviates the representation bias and local optimum problems caused by single paradigm optimisation, thereby improving the global generalisation ability of adversarial perturbations. As shown in Figure 1, MPCAttack enhances the global expressiveness of perturbations through coordinated optimisation of multi-paradigm features, achieving stronger adversarial transferability across heterogeneous MLLM architectures. Extensive experiments on multiple benchmark datasets demonstrate that MPCAttack significantly outperforms state-ofthe-art (SOTA) methods in both targeted and untargeted attack scenarios against open source and closed source MLLMs, confirming its effectiveness and universality. We summarise the main contributions as follows: • MPCAttack, a novel adversarial attack framework that supports both targeted and non-targeted attacks, effectively generating transferable adversarial examples against MLLMs. • A joint adversarial optimisation strategy, harmonising aggregated features derived from multiple large-scale learning paradigms through multi-paradigm collaborative optimisation. • Extensive experimental analysis demonstrates that MPCAttack achieves superior attack performance compared to SOTA methods, highlighting the importance of multi-paradigm collaboration in revealing the vulnerabilities of MLLMs.


## 2. Related Work


### 2.1. Adversarial Attacks


Adversarial attacks are a key area for evaluating model robustness, exposing vulnerabilities in deep neural networks through carefully designed perturbations [10, 16, 27, 28, 32, 38]. With the rise of multimodal models processing both visual and textual inputs, multimodal adversarial attacks have gained increasing attention, particularly in black-box settings focused on improving transferability [5, 15, 18, 24]. AttackVLM [51] aligns image-text and image-image features using pretrained vision-language models to generate targeted attacks on MLLMs. AnyAttack [50] leverages self-supervised contrastive learning on large unlabeled datasets to produce targeted adversarial examples without labels. X- Transfer [23] dynamically selects a few suitable surrogate models from a large search space to create universally transferable examples. Chain of Attack (CoA) [48] iteratively


<!-- Source PDF: page 3/17 -->


updates adversarial examples through multimodal semantic optimization, enhancing transferability and efficiency. M- Attack [29] applies image augmentations and CLIP ensemble surrogates for robust attacks on closed-source MLLMs like GPT-4o. FOA-Attack [25] further improves attack effectiveness using Feature Optimal Alignment and dynamic model weight integration.


### 2.2. Multi-Modal Large Language Models


Multi-modal large language models (MLLMs) achieve significant improvements in multi-modal understanding and reasoning by integrating visual and textual information. These models learn rich visual-semantic representations from large-scale image-text data, demonstrating excellent performance in tasks such as image captioning [6, 21, 43], visual question answering [33, 35], and cross-modal reasoning [20, 47]. Open-source MLLMs such as LLaVA [30, 31], Qwen-VL [2], and InternVL [7, 53] are jointly trained on large-scale image-text datasets, enabling them to generate high-quality multimodal textual responses while supporting complex visual understanding. Some closed-source commercial models, such as GPT-5, Claude, and Gemini [8, 42], further enhance multi-modal understanding in terms of complex reasoning and real-world adaptability. Despite their strong performance in multi-modal under-standing, MLLMs still face significant challenges in adversarial robustness. This work exposes the security vulnerabilities of MLLMs against MPCAttack, providing new insights for improving their robustness.


### 2.3. Large-Scale Learning Paradigms


With the rapid growth of computational power and data scale, large-scale representation learning has achieved remarkable progress in visual and semantic understanding, giving rise to several dominant paradigms that underpin modern multimodal and vision-centric systems [13, 14, 17, 46]. In this study, we consider three representative paradigms: Cross-Modal Alignment [22, 41], Multi-modal Understanding [2, 31, 53], and Visual Self-Supervised Learning [3, 19, 40]. Cross-Modal Alignment, exemplified by vision-language models (VLMs) such as CLIP [37] and SigLIP [44], learns the correspondence between large-scale image and text pairs within a shared feature space, thereby achieving efficient feature alignment and significantly enhancing cross-modal representation consistency and generalization. Multi-modal Understanding, represented by MLLMs such as InternVL [53] and Qwen-VL [2], goes beyond feature alignment by integrating visual and textual representations within a unified joint space, enabling deep understanding and multi-step reasoning over visual information. Visual Self-Supervised Learning focuses on learning visual representations from large-scale unlabeled image data, as seen in models like DINOv2 [34], which provide


high-quality visual features for downstream multimodal tasks. These large-scale learning paradigms collectively provide complementary perspectives on visual semantics, encompassing aspects ranging from unimodal structural encoding to multimodal alignment and understanding, thereby forming the foundation of MPCAttack framework.


## 3. Methodology


### 3.1. Preliminaries


Given a source image xs and a target image xt, the goal of transferable adversarial attacks against MLLMs is to leverage the surrogate model f to generate an adversarial example xadv = xs + δ, such that the output response of xadv on the target MLLMs is as close as possible to the output response or ground-truth answer of xt. Formally, a transferable adversarial attack can be formulated as an optimization problem that minimizes a feature distance or similarity loss on the surrogate model, subject to perceptual imperceptibility or norm constraints:


![Equation (1) — transferable attack objective](MPCAttack_assets/page_03_visual_01.png)

*Equation (1) — transferable attack objective (PDF, tr. 3).*


where L represents the loss function and ϵ represents the maximum perturbation strength.


### 3.2. Multi-Paradigm Collaborative Attack


Most existing studies [25, 29] rely on surrogate models based on a single learning paradigm to generate adversarial examples. Although such methods can achieve certain attack effectiveness on models with similar architectures, they struggle to generalize across diverse representation spaces of target models due to significant differences in feature representations among different paradigms. Consequently, adversarial examples generated from the single-paradigm surrogates often exhibit limited transferability. To address this limitation, we propose a Multi-Paradigm Collaborative Adversarial Attack (MPCAttack) framework. The core idea is to fully exploit the visual and semantic features captured by different learning paradigms and perform feature-level collaborative optimization, thereby generating adversarial examples with enhanced generalization and transferability across MLLMs. An overview of the proposed MPCAttack framework is illustrated in Figure 2. In the adversarial example generation stage, given a target image xt and a source image xs, we first randomly initialize an adversarial perturbation δ and apply it to xs to obtain the adversarial example xadv = xs + δ. Subsequently, MPCAttack simultaneously employs image encoders from three types of large-scale learning paradigms, including the cross-modal alignment paradigm fcI (e.g., CLIP), the multi-modal under-standing paradigm fm (e.g., InternVL3), and the visual self-supervised learning paradigm fv (e.g., DINOv2), to extract


<!-- Source PDF: page 4/17 -->


![Figure 2 — MPCAttack framework and attack evaluation pipeline](MPCAttack_assets/page_04_visual_01.png)

*Figure 2 — MPCAttack framework and attack evaluation pipeline (PDF, tr. 4).*


image feature representations of xt, xs, and xadv:


![Equation (2) — three-paradigm image features](MPCAttack_assets/page_04_visual_02.png)

*Equation (2) — three-paradigm image features (PDF, tr. 4).*


The cross-modal alignment paradigm is typically trained on large-scale image–text pairs to optimize the consistency between visual and textual encoders within a shared semantic space, thereby learning high-quality aligned visual-textual embeddings. The multi-modal understanding paradigm jointly trains visual encoders with language models, enabling reasoning and generation across modalities within a unified semantic space. To fully exploit the complementary advantages of these two paradigms in semantic abstraction and representation, we input the xt and xs into the text generator of the multi-modal understanding model fmg to extract the semantic information of xt and xs, generating the target description and source description, respectively. These generated descriptions are then encoded by the text encoder fcT of the cross-modal alignment model to obtain high-level semantic feature representations:


![Equation (3) — text features](MPCAttack_assets/page_04_visual_03.png)

*Equation (3) — text features (PDF, tr. 4).*


The image and text features extracted from the cross-modal alignment model are fused through weighted integration to yield joint feature representations that possess stronger se-


mantic consistency and cross-modal representation:


![Equation (4) — cross-modal feature fusion](MPCAttack_assets/page_04_visual_04.png)

*Equation (4) — cross-modal feature fusion (PDF, tr. 4).*


where λ is a weighting factor controlling the balance between visual and textual contributions. Multi-Paradigm Collaborative Optimization. Different learning paradigms emphasize distinct aspects of feature representation within their respective embedding spaces. Optimizing adversarial perturbations directly within a single paradigm-specific space often causes the perturbation to overfit the representational bias of that paradigm, leading to suboptimal solutions and limited transferability. Therefore, we propose a Multi-Paradigm Collaborative Optimization (MPCO) strategy, which leverages feature representations from multiple learning paradigms to encourage adversarial perturbations to adaptively focus on the most informative regions across paradigms, thereby enhancing semantic generalization and transferability. Specifically, these multi-paradigm features are concatenated to form multi-paradigmatic feature representation:


![Equation (5) — normalized feature aggregation](MPCAttack_assets/page_04_visual_05.png)

*Equation (5) — normalized feature aggregation (PDF, tr. 4).*


<!-- Source PDF: page 5/17 -->


![Tables 1–2 — open- and closed-source model results on ImageNet](MPCAttack_assets/page_05_visual_01.png)

*Tables 1–2 — open- and closed-source model results on ImageNet (PDF, tr. 5).*


Here, each extracted feature is ℓ2-normalized to maintain scale consistency across paradigms. Then, MPCO performs contrastive matching on the aggregated features to achieve global-level collaborative optimization of adversarial representations. Specifically, the contrastive matching minimizes the distance between zadv and zt while maximizing the distance between zadv and zs, thereby guiding the perturbation direction toward global consistency under the joint representation of different paradigm features. The optimization objective can be formalized as follows:


![Equation (6) — contrastive matching objective](MPCAttack_assets/page_05_visual_02.png)

*Equation (6) — contrastive matching objective (PDF, tr. 5).*


(6) where sim(·, ·) represents cosine similarity, τ is a temperature coefficient controlling the sharpness of similarity distribution, and ω is a balancing factor that regulates the tradeoff between attracting positive pairs and repelling nega-


tive pairs. By aggregating features from multiple learning paradigms, MPCO expands the global receptive field and focuses optimization on the most discriminative semantic regions. This mitigates the representational bias of single-paradigm models, yielding richer, more consistent global representations and thereby enhancing the transferability of adversarial examples to unseen MLLMs.


During the inference phase attacking MLLMs, the generated adversarial examples are fed into the victim black-box MLLM (e.g., GPT-5) to obtain the adversarial response. Meanwhile, the source and target images are separately input into the same victim model to generate the source response and target response, respectively. Subsequently, all three responses are passed to an evaluation model (e.g., GPT-4o-mini). For untargeted attacks, the semantic similarity between the source response and the adversarial response is computed, whereas for targeted attacks, the sim-


<!-- Source PDF: page 6/17 -->


![Tables 3–4 — results on the MME dataset](MPCAttack_assets/page_06_visual_01.png)

*Tables 3–4 — results on the MME dataset (PDF, tr. 6).*


ilarity between the target response and the adversarial response is measured. The resulting similarity score is then compared with a predefined threshold to determine whether the attack is successful. When ground-truth responses are available for the source and target images, these reference answers can be used instead of the model-generated responses to provide a more reliable reference, yielding a more accurate assessment of adversarial effectiveness.


## 4. Experiments


### 4.1. Experimental Setting


Datasets. Following [25, 29], we adopt 1,000 images from the ImageNet [9] subset used in the NIPS 2017 Adversarial Attacks and Defenses Competition. To further evaluate the generalization capability of our method across different domains, we conduct experiments on two widely used multimodal benchmarks: Flickr30K [36] and MME [4].


The Flickr30K dataset comprises approximately 31,783 images collected from Flickr, each annotated with five humanwritten natural language descriptions. We select 1,000 images and their corresponding captions as source–target pairs for evaluation. The MME dataset serves as a comprehensive benchmark for assessing the multi-modal understanding ability of large language models, where each sample involves yes/no questions designed to directly reflect the factual correctness of model responses.


Victim black-box models. We evaluate the transferability of adversarial examples on both open-source and closed-source MLLMs. The open-source models include Qwen2.5-VL-7B, InternVL3-8B, LLaVA-1.5-7B, and GLM-4.1V-9B-Thinking. All open-source MLLMs are evaluated using the VLMEvalKit [12] toolkit to ensure consistency. The closed-source models include GPT-4o, GPT- 5, Claude-3.5, and Gemini-2.0. For these models, the text


<!-- Source PDF: page 7/17 -->


![Figure 3 — adversarial images and perturbations](MPCAttack_assets/page_07_visual_01.png)

*Figure 3 — adversarial images and perturbations (PDF, tr. 7).*


![Figure 4 — qualitative attack examples](MPCAttack_assets/page_07_visual_02.png)

*Figure 4 — qualitative attack examples (PDF, tr. 7).*


prompt of these models is set to “Describe this image in one concise sentence, no longer than 20 words.” Baselines. We compare the MPCAttack with five advanced transferable adversarial attack methods for MLLMs, including AnyAttack [50], CoA [48], X-Transfer [23], M- Attack [29], and FOA-Attack [25]. All methods follow their original settings to generate adversarial examples. Implementation details. We adopt CLIP [37], InternVL3- 1B [53], and DINOv2 [34] as the surrogate models for the cross-modal alignment paradigm, multi-modal understanding paradigm, and visual self-supervised paradigm, respectively. The perturbation budget is set to ϵ = 16/255 under the ℓ∞-norm constraint, with an attack step size of 1/255 and a total of 300 optimization iterations. The weighting factor λ is set to 0.6, the temperature coefficient τ for L is set to 0.2, and the balance coefficient ω is set to 2. All experiments are conducted on a single NVIDIA RTX 3090 GPU. Evaluation metrics. Following [25], we adopt the widely recognized LLM-as-a-judge framework for evaluation. Specifically, we employ the same victim model to generate textual descriptions for the source, target, and adversarial images, and then compute their semantic similarity using GPTScore. If the dataset provides ground-truth


captions (e.g., Flickr30K), these captions are used as textual references. For targeted attacks, an attack is considered successful when the similarity score between the adversarial image and the target image exceeds threshold (0.5), indicating that they convey the same semantic content. For untargeted attacks, success is determined when the similarity score between the adversarial image and the source image falls below threshold (0.5), suggesting that the adversarial example no longer preserves the semantic meaning of the source image. Comprehensive evaluation prompts and additional implementation details are provided in the supplementary material.


### 4.2. Experimental Results


We evaluate various transferable attack methods on multiple open-source and closed-source MLLMs, with results summarized in Table 1 and Table 2. MPCAttack consistently achieves the highest attack success rate (ASR) and semantic similarity (AvgSim) across both targeted and untargeted settings, demonstrating its superior transferability. On open-source models, it achieves an ASR of 63.33% in the targeted setting, substantially outperforming existing methods. In the untargeted scenario, MPCAttack further boosts ASR to 92.10%, indicating stronger attack efficacy and semantic deviation. Its effectiveness extends to closed-source models, highlighting remarkable generalization. By contrast, methods such as CoA show limited transferability due to reliance on a lightweight single-paradigm model, making MPCAttack the robust and generalizable approach for generating transferable adversarial examples. Table 3 and Table 4 report MPCAttack’s results on the Flickr30K dataset, further validating its robustness across datasets. On open-source models, MPCAttack achieves a targeted ASR of 29.54%, significantly surpassing FOAAttack (15.41%). In the untargeted setting, it attains 63.99% ASR, demonstrating strong attack success and semantic deviation. Notably, the overall ASR on the Flickr30K dataset is relatively low. This may be attributed to the fact that each image in Flickr30K is associated with five captions, each describing the image from different per-


<!-- Source PDF: page 8/17 -->


![Figure 5 — ablation results](MPCAttack_assets/page_08_visual_01.png)

*Figure 5 — ablation results (PDF, tr. 8).*


spectives. Consequently, MLLMs-generated descriptions may not comprehensively capture all semantic aspects of images, leading to a reduced ASR. Figure 3 illustrates the adversarial examples and perturbations generated by different methods, showing that the perturbations produced by MPCAttack better capture the characteristics of the target images. Figure 4 presents examples of MPCAttack successfully misleading closed-source MLLMs in their responses. These results demonstrate MPCAttack’s ability to generate globally optimized, highly transferable adversarial perturbations, advancing multimodal security research. More results on the MME dataset and visualization are provided in the supplementary material.


### 4.3. Ablation Study


Impact of multi-paradigm collaboration. Figure 5 presents the contribution of each learning paradigm to MPCAttack’s transferability. Removing any component consistently reduces ASR and AvgSim, verifying that all modules are indispensable. Notably, excluding the cross-modal alignment paradigm leads to the most significant degradation, highlighting its central role due to the strong alignment between MLLM visual encoders and cross-modal representations. Removing MPCO also markedly weakens performance, particularly on challenging models such as GLM- 4.1V-9B-Thinking, demonstrating its importance for multi-paradigm feature aggregation and global optimization. We further examine the influence of specific backbone models. Replacing CLIP with SigLIP2 [44] decreases transfer-


![Figure 6 — effect of weighting factor lambda](MPCAttack_assets/page_08_visual_02.png)

*Figure 6 — effect of weighting factor lambda (PDF, tr. 8).*


ability, whereas substituting InternVL3-1B with the larger InternVL3-2B improves it, indicating that CLIP provides stronger transferable adversarial signals and that larger multimodal models enhance transferability at increased computational cost. The performance gap between DINOv2 and DINOv3 [40] is marginal. Impact of weighting factor λ. Figure 6 shows the average attack performance of MPCAttack under different values of λ on open-source MLLMs, which controls the fusion ratio between image and text features extracted from the cross-modal alignment model. This parameter balances the contributions of visual and linguistic semantics in the joint feature representation. When λ is too small, the model over-relies on text features, resulting in insufficient visual representation and adversarial perturbations that miss fine-grained visual details. Conversely, a too-large λ emphasizes image features, reducing semantic consistency and causing an imbalance in the cross-modal representation. An intermediate λ achieves an optimal trade-off, producing adversarial examples with stronger transferability. Notably, λ = 1 (image-only features) does not attain optimal performance, indicating that relying solely on the visual modality cannot fully capture the critical semantic information in images, limiting the semantic consistency and transferability of adversarial examples.


## 5. Conclusion


In this paper, we proposed MPCAttack, a novel transferable adversarial attack framework that jointly optimizes multi-paradigm feature representations to generate adversarial examples against MLLMs. By collaboratively aggregating features from cross-modal alignment, multi-modal under-standing, and visual self-supervised learning paradigms, MPCAttack achieves a unified global optimization that produces more semantically consistent and highly transferable perturbations. Extensive experiments on both open-source and closed-source MLLMs demonstrate that our method consistently achieves superior attack performance compared to SOTA approaches. These findings reveal the persistent vulnerabilities within current MLLMs and high-light the crucial role of MPCAttack in designing more effective and transferable adversarial examples.


<!-- Source PDF: page 9/17 -->


## 6. Acknowledgement


This work was supported in part by the National Natural Science Foundation of China (62332008, 62576152, 62336004), the Basic Research Program of Jiangsu (BK20250104), the Fundamental Research Funds for the Central Universities (JUSRP202504007), and Leverhulme Trust Emeritus Fellowship EM-2025-06-09.


## References


[1] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023. 1 [2] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025. 1, 3 [3] Mathilde Caron, Hugo Touvron, Ishan Misra, Herv´e J´egou, Julien Mairal, Piotr Bojanowski, and Armand Joulin. Emerging properties in self-supervised vision transformers. In Proceedings of the IEEE/CVF international conference on computer vision, pages 9650–9660, 2021. 3 [4] Fu Chaoyou, Chen Peixian, Shen Yunhang, Qin Yulei, Zhang Mengdan, Lin Xu, Yang Jinrui, Zheng Xiawu, Li Ke, Sun Xing, et al. Mme: A comprehensive evaluation benchmark for multimodal large language models. arXiv preprint arXiv:2306.13394, 3, 2023. 6 [5] Huanran Chen, Yichi Zhang, Yinpeng Dong, Xiao Yang, Hang Su, and Jun Zhu. Rethinking model ensemble in transfer-based adversarial attacks. In The Twelfth International Conference on Learning Representations, 2024. 2 [6] Jun Chen, Han Guo, Kai Yi, Boyang Li, and Mohamed Elhoseiny. Visualgpt: Data-efficient adaptation of pretrained language models for image captioning. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 18030–18040, 2022. 3 [7] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, et al. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 24185–24198, 2024. 3 [8] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025. 3 [9] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A large-scale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pages 248–255. Ieee, 2009. 6 [10] Yinpeng Dong, Fangzhou Liao, Tianyu Pang, Hang Su, Jun Zhu, Xiaolin Hu, and Jianguo Li. Boosting adversarial attacks with momentum. In Proceedings of the IEEE con-


ference on computer vision and pattern recognition, pages 9185–9193, 2018. 2 [11] Yinpeng Dong, Huanran Chen, Jiawei Chen, Zhengwei Fang, Xiao Yang, Yichi Zhang, Yu Tian, Hang Su, and Jun Zhu. How robust is google’s bard to adversarial image attacks? arXiv preprint arXiv:2309.11751, 2023. 2 [12] Haodong Duan, Junming Yang, Yuxuan Qiao, Xinyu Fang, Lin Chen, Yuan Liu, Xiaoyi Dong, Yuhang Zang, Pan Zhang, Jiaqi Wang, et al. Vlmevalkit: An open-source toolkit for evaluating large multi-modality models. In Proceedings of the 32nd ACM international conference on multimedia, pages 11198–11201, 2024. 6 [13] Qianhan Feng, Wenshuo Li, Tong Lin, and Xinghao Chen. Align-kd: Distilling cross-modal alignment knowledge for mobile vision-language large model enhancement. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 4178–4188, 2025. 3 [14] Zheren Fu, Lei Zhang, Hou Xia, and Zhendong Mao. Linguistic-aware patch slimming framework for fine-grained cross-modal alignment. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 26307–26316, 2024. 3 [15] Sensen Gao, Xiaojun Jia, Xuhong Ren, Ivor Tsang, and Qing Guo. Boosting transferability in vision-language attacks via diversification along the intersection region of adversarial trajectory. In European Conference on Computer Vision, pages 442–460. Springer, 2024. 2 [16] Ian J Goodfellow, Jonathon Shlens, and Christian Szegedy. Explaining and harnessing adversarial examples. arXiv preprint arXiv:1412.6572, 2014. 2 [17] Jie Gui, Tuo Chen, Jing Zhang, Qiong Cao, Zhenan Sun, Hao Luo, and Dacheng Tao. A survey on self-supervised learning: Algorithms, applications, and future trends. IEEE Transactions on Pattern Analysis and Machine Intelligence, 46(12):9052–9071, 2024. 3 [18] Qi Guo, Shanmin Pang, Xiaojun Jia, Yang Liu, and Qing Guo. Efficient generation of targeted and transferable adversarial examples for vision-language models via diffusion models. IEEE Transactions on Information Forensics and Security, 20:1333–1348, 2024. 2 [19] Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Doll´ar, and Ross Girshick. Masked autoencoders are scalable vision learners. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 16000– 16009, 2022. 3 [20] Wenyi Hong, Weihan Wang, Qingsong Lv, Jiazheng Xu, Wenmeng Yu, Junhui Ji, Yan Wang, Zihan Wang, Yuxiao Dong, Ming Ding, et al. Cogagent: A visual language model for gui agents. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14281– 14290, 2024. 3 [21] Xiaowei Hu, Zhe Gan, Jianfeng Wang, Zhengyuan Yang, Zicheng Liu, Yumao Lu, and Lijuan Wang. Scaling up vision-language pre-training for image captioning. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 17980–17989, 2022. 3 [22] Hailang Huang, Zhijie Nie, Ziqiao Wang, and Ziyu Shang. Cross-modal and uni-modal soft-label alignment for image-


<!-- Source PDF: page 10/17 -->


text retrieval. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 18298–18306, 2024. 3 [23] Hanxun Huang, Sarah Monazam Erfani, Yige Li, Xingjun Ma, and James Bailey. X-transfer attacks: Towards super transferable adversarial attacks on clip. In Forty-second International Conference on Machine Learning, 2025. 2, 7 [24] Xiaojun Jia, Sensen Gao, Qing Guo, Simeng Qin, Ke Ma, Yihao Huang, Yang Liu, Ivor W. Tsang, and Xiaochun Cao. Semantic-aligned adversarial evolution triangle for high-transferability vision-language attack. IEEE Transactions on Pattern Analysis and Machine Intelligence, 47(10): 8489–8505, 2025. 2 [25] Xiaojun Jia, Sensen Gao, Simeng Qin, Tianyu Pang, Chao Du, Yihao Huang, Xinfeng Li, Yiming Li, Bo Li, and Yang Liu. Adversarial attacks against closed-source mllms via feature optimal alignment. arXiv preprint arXiv:2505.21494, 2025. 1, 2, 3, 6, 7 [26] Dehong Kong, Siyuan Liang, Xiaopeng Zhu, Yuansheng Zhong, and Wenqi Ren. Patch is enough: naturalistic adversarial patch against vision-language pre-training models. Visual Intelligence, 2(1):33, 2024. 2 [27] Yuanbo Li, Cong Hu, Rui Wang, and Xiaojun Wu. Hierarchical feature transformation attack: Generate transferable adversarial examples for face recognition. Applied Soft Computing, 172:112823, 2025. 2 [28] Yuanbo Li, Cong Hu, and Xiao-Jun Wu. Transferable stealthy adversarial example generation via dual-latent adaptive diffusion for facial privacy protection. IEEE Transactions on Information Forensics and Security, 20:9427–9440, 2025. 2 [29] Zhaoyi Li, Xiaohan Zhao, Dong-Dong Wu, Jiacheng Cui, and Zhiqiang Shen. A frustratingly simple yet highly effective attack baseline: Over 90% success rate against the strong black-box models of gpt-4.5/4o/o1. In ICML 2025 Workshop on Reliable and Responsible Foundation Models, 2025. 2, 3, 6, 7, 1 [30] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in neural information processing systems, 36:34892–34916, 2023. 3 [31] Haotian Liu, Chunyuan Li, Yuheng Li, and Yong Jae Lee. Improved baselines with visual instruction tuning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 26296–26306, 2024. 3 [32] Xiyao Liu, Jiaxin Hu, Qingying Yang, Ming Jiang, Jianbiao He, and Hui Fang. A divide-and-conquer reconstruction method for defending against adversarial example attacks. Visual Intelligence, 2(1):30, 2024. 2 [33] Duc-Tuan Luu, Viet-Tuan Le, and Duc Minh Vo. Questioning, answering, and captioning for zero-shot detailed image caption. In Proceedings of the Asian Conference on Computer Vision, pages 242–259, 2024. 3 [34] Maxime Oquab, Timoth´ee Darcet, Th´eo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. Dinov2: Learning robust visual features without supervision. Transactions on Machine Learning Research Journal, pages 1–31, 2024. 2, 3, 7


[35] ¨Ovg¨u ¨Ozdemir and Erdem Akag¨und¨uz. Enhancing visual question answering through question-driven image captions as prompts. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1562– 1571, 2024. 3 [36] Bryan A Plummer, Liwei Wang, Chris M Cervantes, Juan C Caicedo, Julia Hockenmaier, and Svetlana Lazebnik. Flickr30k entities: Collecting region-to-phrase correspondences for richer image-to-sentence models. In Proceedings of the IEEE international conference on computer vision, pages 2641–2649, 2015. 6 [37] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International conference on machine learning, pages 8748–8763. PmLR, 2021. 2, 3, 7 [38] Yuchen Ren, Zhengyu Zhao, Chenhao Lin, Bo Yang, Lu Zhou, Zhe Liu, and Chao Shen. Improving adversarial transferability on vision transformers via forward propagation refinement. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 25071–25080, 2025. 2 [39] Christian Schlarmann and Matthias Hein. On the adversarial robustness of multi-modal foundation models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 3677–3685, 2023. 2 [40] Oriane Sim´eoni, Huy V Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Micha¨el Ramamonjisoa, et al. Dinov3. arXiv preprint arXiv:2508.10104, 2025. 3, 8 [41] Quan Sun, Yuxin Fang, Ledell Wu, Xinlong Wang, and Yue Cao. Eva-clip: Improved training techniques for clip at scale. arXiv preprint arXiv:2303.15389, 2023. 3 [42] Gemini Team, Rohan Anil, Sebastian Borgeaud, JeanBaptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, Katie Millican, et al. Gemini: a family of highly capable multimodal models. arXiv preprint arXiv:2312.11805, 2023. 3 [43] Michael Tschannen, Manoj Kumar, Andreas Steiner, Xiaohua Zhai, Neil Houlsby, and Lucas Beyer. Image captioners are scalable vision learners too. Advances in Neural Information Processing Systems, 36:46830–46855, 2023. 3 [44] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025. 3, 8 [45] Weihan Wang, Qingsong Lv, Wenmeng Yu, Wenyi Hong, Ji Qi, Yan Wang, Junhui Ji, Zhuoyi Yang, Lei Zhao, Song XiXuan, et al. Cogvlm: Visual expert for pretrained language models. Advances in Neural Information Processing Systems, 37:121475–121499, 2024. 1 [46] Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai


<!-- Source PDF: page 11/17 -->


Yu, Chong Ruan, et al. Janus: Decoupling visual encoding for unified multimodal understanding and generation. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 12966–12977, 2025. 3 [47] Jiannan Wu, Muyan Zhong, Sen Xing, Zeqiang Lai, Zhaoyang Liu, Zhe Chen, Wenhai Wang, Xizhou Zhu, Lewei Lu, Tong Lu, et al. Visionllm v2: An end-to-end generalist multimodal large language model for hundreds of vision-language tasks. Advances in Neural Information Processing Systems, 37:69925–69975, 2024. 3 [48] Peng Xie, Yequan Bie, Jianda Mao, Yangqiu Song, Yang Wang, Hao Chen, and Kani Chen. Chain of attack: On the robustness of vision-language models against transfer-based adversarial attacks. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 14679–14689, 2025. 1, 2, 7 [49] Ziyi Yin, Muchao Ye, Tianrong Zhang, Tianyu Du, Jinguo Zhu, Han Liu, Jinghui Chen, Ting Wang, and Fenglong Ma. Vlattack: Multimodal adversarial attacks on vision-language tasks via pre-trained models. Advances in Neural Information Processing Systems, 36:52936–52956, 2023. 2 [50] Jiaming Zhang, Junhong Ye, Xingjun Ma, Yige Li, Yunfan Yang, Yunhao Chen, Jitao Sang, and Dit-Yan Yeung. Anyattack: Towards large-scale self-supervised adversarial attacks on vision-language models. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 19900– 19909, 2025. 2, 7 [51] Yunqing Zhao, Tianyu Pang, Chao Du, Xiao Yang, Chongxuan Li, Ngai-Man Man Cheung, and Min Lin. On evaluating adversarial robustness of large vision-language models. Advances in Neural Information Processing Systems, 36:54111–54138, 2023. 2 [52] Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. Minigpt-4: Enhancing vision-language understanding with advanced large language models. In The Twelfth International Conference on Learning Representations, 2024. 1 [53] Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Hao Tian, Yuchen Duan, Weijie Su, Jie Shao, et al. Internvl3: Exploring advanced training and test-time recipes for open-source multimodal models. arXiv preprint arXiv:2504.10479, 2025. 3, 7


<!-- Source PDF: page 12/17 -->


Multi-Paradigm Collaborative Adversarial Attack Against Multi-Modal Large Language Models


## Supplementary Material


In this supplementary material, we provide the algorithm of the proposed MPCAttack, a detailed description of the dataset and evaluation prompt, the experimental results on the MME dataset, the ablation experiments for Multi-Paradigm, the parameter experiments of the loss function, and the visualization of the attack on adversarial examples on closed-source MLLMs.


## 7. A Detailed Algorithm of MPCAttack


The detailed description of the proposed MPCAttack is shown in Algorithm 1.


## 8. Detailed Datasets and Evaluation Prompt


ImageNet. The ImageNet dataset, which is the most commonly used dataset in the field of adversarial attacks, we adopt 1,000 images from the ImageNet subset used in the NIPS 2017 Adversarial Attacks and Defenses Competition following [25, 29]. Flickr30K. The Flickr30K dataset contains approximately 31,783 images collected from Flickr, and each image is accompanied by five natural language descriptions written by humans. As a commonly used multimodal dataset, it has ground truth captions. Therefore, we randomly select 1000 images along with their corresponding captions. During the generation of adversarial examples, we sequentially select source images and select target images in reverse order to produce the adversarial examples. During the evaluation phase, we directly use the ground truth captions as the source and target descriptions to compute similarity scores with the adversarial descriptions. MME. The MME dataset provides a comprehensive benchmark for evaluating the multimodal understanding capabilities of large language models, where each sample contains a yes/no type question designed to directly reflect the accuracy of the model’s responses. It comprises 1,187 images, each paired with two questions corresponding to “yes” and “no” answers. During the generation of adversarial examples, we sequentially select source images and select target images in reverse order to produce the adversarial examples. During the evaluation phase, for targeted attacks, the adversarial examples are paired with the target image’s question and fed into the victim black-box MLLMs, which provide a yes or no answer; the attack is considered successful if the model’s response indicates misclassification. For untargeted attacks, the adversarial examples are paired with the source image’s question and similarly evaluated against the


![Algorithm 1 — MPCAttack pseudocode](MPCAttack_assets/page_12_visual_01.png)

*Algorithm 1 — MPCAttack pseudocode (PDF, tr. 12).*


7: δn+1 = Clip(δn + α · sign(gn+1), −ϵ, ϵ); 8: xn+1 adv = xn adv + δn+1


9: end for 10: return xadv = xN adv


victim black-box MLLMs. Notably, we only use the question corresponding to the “yes” answer for evaluation, as in practice we found that the “no” question often does not correspond to the associated image, making it incapable of reliably reflecting whether the adversarial sample successfully succeeds and thus unsuitable for a proper assessment.


Evaluation prompt. Following [25], we adopt the same way to evaluate the adversarial performance. Below is the detailed evaluation prompt used to assess semantic similarity between textual inputs. The “{text1}” and “{text2}” are used as placeholders for text inputs. The evaluation prompt template is shown in Figure 7.


## 9. Detailed Models


*Table 5 lists the models used by each paradigm. Here, ”main” indicates the primary model used, while ”ablation” represents the other models employed in the ablation study in Figure 5. Because the current commonly used image encoders of MLLMs tend to be pre-trained models that are trained using the cross-modal alignment paradigm. Therefore, we mainly adopt the CLIP framework as the main paradigm and integrate three different-sized CLIP models.*


<!-- Source PDF: page 13/17 -->


![Figure 7 — evaluation prompt template](MPCAttack_assets/page_13_visual_01.png)

*Figure 7 — evaluation prompt template (PDF, tr. 13).*


![Table 5 — models and learning paradigms](MPCAttack_assets/page_13_visual_02.png)

*Table 5 — models and learning paradigms (PDF, tr. 13).*


## 10. Experimental Results on MME dataset


Tables 6 and 7 present the attack success rates of different methods on both open-source and closed-source MLLMs. Across all settings, MPCAttack consistently delivers the highest ASR, demonstrating strong generalization in both targeted and untargeted attack scenarios. On open-source MLLMs, MPCAttack yields clear performance gains, particularly on InternVL3-8B and glm-4.1v- 9b-thinking, where it surpasses FOA-Attack by large margins in both attack types. Its average ASR improves by 5.90% in targeted and 9.29% in untargeted settings, confirming the effectiveness of multi-paradigm collaborative optimization. On closed-source MLLMs, the superiority of MPCAttack is even more pronounced. It achieves the highest ASR on all models, outperforming FOA-Attack by 5.35% (targeted) and 6.22% (untargeted) on average. The improvements on challenging models such as GPT-


5 and Claude-4.5 indicate stronger transferability to unseen architectures with distinct training pipelines. The results demonstrate that MPCAttack enhances attack transferability across diverse model families, highlighting the advantage of aggregating multi-paradigm representations for globally optimized adversarial perturbations.


## 11. Attack performance under defense mechanisms and diverse settings


We evaluate our method under representative defense strategies (e.g., DiffPure) as well as diverse input conditions (e.g., additive noise). As shown in Table 8, MPCAttack largely preserves its attack effectiveness under these challenging settings. Moreover, compared with M-Attack and FOAAttack, MPCAttack exhibits significantly less performance degradation when facing defense mechanisms and environmental variations, demonstrating its superior robustness.


## 12. Ablation Study for Multi-Paradigm


The results in Table 9 clearly demonstrate the effectiveness of incorporating the Multi-Paradigm mechanism. For both M-Attack and FOA-Attack, adding the Multi-Paradigm module consistently improves ASR and semantic similarity across all victim models in both targeted and untargeted settings. These gains indicate that integrating complementary paradigm-specific representations can enrich gradient signals and provide more coherent optimization guidance, thereby enhancing the overall attack strength. However, despite these improvements, the Multi-Paradigm–enhanced


<!-- Source PDF: page 14/17 -->


variants still fall short of MPCAttack. This gap high-lights an important limitation of directly extending existing methods: although they benefit from additional paradigms, their optimization remains largely independent across feature types. Such optimization can lead to redundant gradient directions, restricting their ability to fully leverage complementary information. In contrast, MPCAttack jointly optimizes multi-paradigm features in a unified framework, enabling coordinated gradient alignment and globally consistent perturbation updates. This integrated optimization yields more effective and transferable adversarial perturbations, outperforming all baselines by a clear margin.


## 13. Analysis of Loss-Function Parameter Effects


Since the loss function L contains two parameters, where τ is a temperature coefficient that controls the sharpness of the similarity distribution, and ω is a balancing factor that regulates the trade-off between positive pairs and negative pairs. Table 10 evaluates the influence of the temperature coefficient τ and the balancing factor ω in the loss function. As τ controls the sharpness of the similarity distribution, overly small values lead to unstable optimization and poor ASR, while excessively large values oversmooth the distribution and weaken contrastive guidance. Moderate values (e.g., τ=0.2–0.4) achieve the best balance and yield consistently strong performance. Meanwhile, ω regulates the trade-off between positive and negative pairs: small values overemphasize source separation and hinder targeted alignment, whereas overly large values bias the optimization toward positive pairs and reduce discriminability. Intermediate settings (e.g., ω=2–3) provide the most effective tradeoff.


## 14. Visualization


*Figure 8 shows the description of commercial LVLMs for the adversarial images generated by SADCA. It can be seen that it is capable of effectively attacking various commercial MLLMs.*


<!-- Source PDF: page 15/17 -->


![Tables 6–9 — supplementary results and ablation studies](MPCAttack_assets/page_15_visual_01.png)

*Tables 6–9 — supplementary results and ablation studies (PDF, tr. 15).*


<!-- Source PDF: page 16/17 -->


![Table 10 — parameter experiments](MPCAttack_assets/page_16_visual_01.png)

*Table 10 — parameter experiments (PDF, tr. 16).*


<!-- Source PDF: page 17/17 -->


![Figure 8 — qualitative examples on commercial MLLMs](MPCAttack_assets/page_17_visual_01.png)

*Figure 8 — qualitative examples on commercial MLLMs (PDF, tr. 17).*
